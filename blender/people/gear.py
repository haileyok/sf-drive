"""What people on bicycles wear besides: helmets with vents and straps, a box for food on the back, a band round the trousers. Pieces as in things.py; the helmet is part 9.
Everything on the box is an invented company's."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
import bake, paint, things
from extras import solid
from forms import Grid, biggest, even, smooth
from hair import Head
from mh import BI, norm, normals
from paint import fbm, line, noise, stitches
from things import Cloth, band, box, facing_out, on, shell

smax = lambda a, b, k: np.maximum(a, b) + np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)
CAP = []                                                             # what the hair goes under, of the helmet made last
FONTS = os.path.expanduser("~/scratch-ref/sf-drive/raw/items/fonts/")


def helmet(w, model="town", colour=(.60, .60, .58), rim=(.02, .02, .022), **k):
    """a shell of foam with a skin of plastic. road: long slots, drawn out behind; town: rounder, fewer slots, a short peak that belongs to it"""
    H = Head(w); s, ey, zc, top = H.k, H.ey, H.zc, H.top; road = model == "road"; G = Grid([-.145, ey - .035, zc - .20], [.145, top + .075, zc + .18], .0026); g = G.points(); F = gaussian_filter(H.far(g).reshape(G.n), 6.).ravel()
    x, y, z = g[:, 0], g[:, 1] - ey, g[:, 2] - zc; up = smooth(.03, .115, y); back = smooth(-.02, -.12, z)
    e = .0235 + .009 * up + (.016 * back * smooth(.005, .06, y) if road else .003 * back) - .002 * smooth(.05, .10, np.abs(x)); inner = .0085 + .0045 * up
    # the rim: over the brows, up over the ears, down behind
    a = np.degrees(np.arctan2(np.abs(x), z)); low = s * np.interp(a, [0, 25, 50, 72, 95, 125, 150, 180], [.044, .043, .036, .020, .016, -.004, -.014, -.016] if road else [.040, .039, .033, .019, .013, -.008, -.022, -.026]); body = smax(F - e, low - y, .007)
    c0 = .012; r = np.hypot(x, y - c0); la = np.degrees(np.arctan2(x, y - c0)); slot = np.full(len(g), 9.)
    def cut(a0, z0, z1, wide, turn=0.):                                          # a slot along the head at the angle a0 to the side, from z0 to z1
        nonlocal slot
        for sg in ((1, -1) if a0 else (1,)): m = (z - (z0 + z1) / 2) / ((z1 - z0) / 2); d = np.abs(r * np.radians(la - sg * (a0 + turn * m))) - wide / 2 * np.sqrt(np.maximum(1 - .55 * np.clip(m, -1, 1) ** 2, .1)); l = np.abs(z - (z0 + z1) / 2) - (z1 - z0) / 2; slot = np.minimum(slot, smax(d, l, .008))
    if road:
        for q in ((0, .030, .135, .017), (0, -.075, .008, .016), (0, -.165, -.100, .014), (21, .018, .128, .015, -2), (21, -.090, -.004, .014, 3), (22, -.160, -.112, .012), (43, .006, .112, .014, -4), (43, -.100, -.018, .013, 4), (64, -.012, .082, .012, -5), (64, -.100, -.034, .012, 5)): cut(*q)
    else:
        for q in ((0, .062, .112, .015), (0, -.045, .020, .013), (24, .048, .100, .013, -2), (24, -.050, .012, .012), (24, -.125, -.080, .012), (50, .010, .062, .011, -3), (50, -.085, -.035, .011)): cut(*q)
    shellF = smax(body, inner - F, .003); shellF = smax(shellF, -slot, .004); v, f = G.surface(gaussian_filter(shellF.reshape(G.n), .7)); v, f, _ = biggest(v, f); v, f = even(v, f, .0046); f = facing_out(v, f, [0, ey, zc]); n = normals(v, f)
    # which side is out: the plastic runs over the outside, the foam shows in the slots and below
    at = lambda q, p: G.at(q.reshape(G.n), p, 1); A = np.zeros((len(v), 7)); A[:, 0] = at(F - e, v); A[:, 1] = at(y - low, v); A[:, 3] = at(slot, v); A[:, 4:] = v - [0, ey, zc]; q = dict(x=v, n=n, f=f, A=A, W=on(len(v), ("head", 1.)), kind="helmet", part=9, paint=("helmet", dict(colour=colour, rim=rim, road=road, **k)), over=H)
    # what hair has to go under: a smooth cap at the inner side of the foam
    t = Grid([-.13, ey - .03, zc - .15], [.13, top + .04, zc + .15], .004); p = t.points(); Fi = gaussian_filter(H.far(p).reshape(t.n), 3.5).ravel(); vv, ff = t.surface((Fi - .012).reshape(t.n)); ff = facing_out(vv, ff, [0, ey, zc]); lowat = lambda p: p[:, 1] - ey - s * np.interp(np.degrees(np.arctan2(np.abs(p[:, 0]), p[:, 2] - zc)), [0, 25, 50, 72, 95, 125, 150, 180], [.044, .043, .036, .020, .016, -.004, -.014, -.016]); B = np.zeros((len(vv), 7)); B[:, 1] = lowat(vv); cap = dict(x=vv, n=normals(vv, ff), f=ff, A=B, plane=lowat, over=H)
    for o in (q,): o |= dict(x0=o["x"], n0=o["n"], x1=o["x"], n1=o["n"])
    CAP[:] = [cap]; q["model"] = model; return [q]


def straps(w, P, colour=(.022, .022, .024), **k):
    """two bands from the rim of the helmet meet below each ear; one goes on under the chin, with a buckle. They lie on the skin and on short hair, and below long hair"""
    he = next(p for p in P if p["kind"] == "helmet"); H = he["over"]; ey, zc = H.ey, H.zc; sk = P[0]; xe = sk["face"]["xe"]; hd = sk["W"][:, [BI["head"], BI["neck"]]].sum(1) > .5; hd &= np.isin(np.arange(len(sk["x"])), np.unique(sk["f"])); hr = [p for p in P if p["kind"] in ("hair", "beard") and (p["kind"] == "beard" or p["x"][:, 1].min() > ey - .085)]; X = np.vstack([sk["x"][hd]] + [h["x"] for h in hr]); N = np.vstack([sk["n"][hd]] + [h["n"] for h in hr]); T0 = cKDTree(X); W1 = on(1, ("head", 1.)); S = []; low = he["x"][(he["A"][:, 1] < .010) & (he["A"][:, 0] < -.006)]; T = cKDTree(low); up = lambda p: low[T.query(p)[1]] + [0, .006, 0]
    head = sk["x"][sk["W"][:, BI["head"]] > .5]; jaw = head[(np.abs(head[:, 0]) < .012) & (head[:, 2] > zc + .05) & (head[:, 1] < ey - .06)]; ch = jaw[np.argmin(jaw[:, 1])]                        # the lowest place of the chin
    def lay(C, wide=.0145, step=.0045, ends=(1, 1)):
        C = np.array(C); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; m = int(d[-1] / step) + 2; Q = np.stack([np.interp(np.linspace(0, d[-1], m), d, C[:, j]) for j in range(3)], 1); e = np.minimum(np.arange(m), m - 1 - np.arange(m)) * step
        for r in range(60):                                                       # taut, but never inside the skin
            Q[1:-1] += .4 * ((Q[2:] + Q[:-2]) / 2 - Q[1:-1]); dd, i = T0.query(Q, 8); g = ((Q[:, None] - X[i]) * N[i]).sum(-1); g = np.where(dd < dd[:, :1] + .006, g, -9).max(1); n = norm(N[i[:, 0]]); q = np.maximum(.0016 - g, 0); q[[0, -1]] = 0; Q = Q + n * np.minimum(q, .01)[:, None]
        n = norm(N[T0.query(Q, 12)[1]].sum(1))
        for _ in range(8): n = norm(n + np.r_[n[1:], n[-1:]] + np.r_[n[:1], n[:-1]])
        S.append(band(Q, n, wide, .0016, np.tile(W1, (len(Q), 1)))); return Q, n
    Y = {sg: np.array([sg * (xe - .004), ey - .070, zc + .028]) for sg in (-1, 1)}; C = [up([-xe, ey + .02, zc + .050]), Y[-1], [-.040, ch[1] + .010, ch[2] - .040], ch + [0, -.004, -.026], [.040, ch[1] + .010, ch[2] - .040], Y[1], up([xe, ey + .02, zc + .050])]; Q, n = lay(C)
    for sg in (-1, 1): lay([up([sg * xe, ey, zc - .055]), np.array([sg * (xe + .002), ey - .040, zc - .012]), Q[np.argmin(np.linalg.norm(Q - Y[sg], axis=1))]])
    i = np.argmin(np.linalg.norm(Q - np.array([.028, ch[1], ch[2] - .034]), axis=1)); t = norm(Q[i + 1] - Q[i - 1]); R = np.stack([t, n[i], np.cross(t, n[i])], 1); u = Grid([-.024, -.010, -.016], [.024, .010, .016], .003); vv, ff = u.surface(box(u.points(), (.017, .0042, .0105), .0035).reshape(u.n)); vv = vv @ R.T + Q[i] + n[i] * .003; S.append((vv, facing_out(vv, ff, vv.mean(0)), np.tile(W1, (len(vv), 1))))
    b = solid(S, "straps", 9); b["paint"] = ("bag", dict(colour=colour, trim=colour, strap=True)); return [b]


def words(text, font, size, wide, high):
    """letters as a picture of shares, to be looked up"""
    im = Image.new("L", (wide, high), 0); d = ImageDraw.Draw(im); face = lambda: ImageFont.truetype(FONTS + font, size) if os.path.exists(FONTS + font) else ImageFont.load_default(); room = lambda: d.multiline_textbbox((0, 0), text, font=face(), align="center", spacing=size * .12)
    while size > 40 and room()[2] - room()[0] > wide * .96: size -= 4
    f, b = face(), room(); d.multiline_text(((wide - b[0] - b[2]) / 2, (high - b[1] - b[3]) / 2), text, font=f, fill=255, align="center", spacing=size * .12); return np.asarray(im, float) / 255


def crate(w, P, colour=(.035, .20, .17), trim=(.02, .02, .022), text="BAO\nBOLT", font="ArchivoBlack-Regular.ttf", ink=(.80, .76, .62), wide=.41, high=.41, deep=.36, seed=5, **k):
    """the insulated box of those who bring food, on two broad straps"""
    c = Cloth(w, P); J = w.J; yt = J["neck"][1] + .015; X = c.x; back = X[(np.abs(X[:, 0]) < .13) & (X[:, 1] < yt - .06) & (X[:, 1] > yt - high)]; zb = np.percentile(back[:, 2], 3) + .010; o = np.array([0, yt - high / 2, zb - deep / 2]); G = Grid(o - [wide / 2 + .03, high / 2 + .03, deep / 2 + .03], o + [wide / 2 + .03, high / 2 + .03, deep / 2 + .03], .0064); g = G.points(); p = g - o; puff = lambda a, b: (1 - (2 * a) ** 2) * (1 - (2 * b) ** 2)
    m = p / [wide, high, deep]; m = np.clip(m, -.5, .5); q = p.copy(); q[:, 2] /= 1 + .055 * puff(m[:, 0], m[:, 1]); q[:, 0] /= 1 + .040 * puff(m[:, 2], m[:, 1]); q[:, 1] = np.where(p[:, 1] > 0, p[:, 1] / (1 + .020 * puff(m[:, 0], m[:, 2]) - .012), p[:, 1]); F = box(q, (wide / 2, high / 2, deep / 2), .016) + .009 * (fbm(g + 7, 9, 3, seed) - .5) + .0035 * np.exp(-((p[:, 1] - high / 2 + .052) / .006) ** 2)
    v, f = shell(G, F, .0085); A = np.zeros((len(v), 7)); A[:, 4:] = v - o; W = on(len(v), ("bag", .8), ("chest", .2)); b = dict(x=v, n=normals(v, f), f=f, A=A, W=W, kind="crate", part=6, size=(wide, high, deep), paint=("crate", dict(colour=colour, trim=trim, text=text, font=font, ink=ink, **k))); S = []; ys = J["uarmL"][1] + .05
    for sg in (-1, 1):
        zf = J["chest"][2] + .11; C = [(sg * .075, yt - .075, zb + .004), (sg * .085, yt - .015, zb + .03), (sg * .096, ys + .05, J["neck"][2] + .01), (sg * .106, ys - .06, zf + .03), (sg * .120, ys - .20, zf + .03), (sg * .170, ys - .30, J["spine"][2] + .02), (sg * .160, yt - high + .12, zb + .02), (sg * .140, yt - high + .07, zb - .012)]; Q, n, W_ = c.taut(C, .0025); u = np.linspace(0, 1, len(Q)); pad = smooth(.60, .52, u); e = np.maximum(smooth(.06, .0, u), smooth(.90, 1., u))[:, None]; W_ = W_ * (1 - e) + on(1, ("bag", .8), ("chest", .2)) * e; S.append(band(Q, n, .026 + .038 * pad * smooth(0, .05, u), .0028 + .0065 * pad, W_))
    s = solid(S, "straps", 6); s["paint"] = ("bag", dict(colour=trim, trim=trim, strap=True)); return [b, s]


# ------------------------------------------------------------------ paint

def helmet_(q, colour=(.6, .6, .58), rim=(.02, .02, .022), road=True, second=None, **k):
    A, p = q["A"], q["A"][:, 4:7]; out = A[:, 0]; skin = smooth(-.0052, -.0040, out) * smooth(-.0005, .0012, A[:, 3]); c = 1 + .05 * (fbm(p, 24, 3, 2) - .5); edge = line(out + .0046, .0011) * smooth(-.0005, .0012, A[:, 3]); low = smooth(.0125, .0118, A[:, 1]); C = np.tile(np.array(colour, float), (len(p), 1))
    if second is not None: a = np.abs(p[:, 0]) - .030 - .16 * np.maximum(.05 - p[:, 2], 0) * .3; m = smooth(.0008, -.0008, a) if road else smooth(.030, .029, p[:, 1]) ; C = C * (1 - m[:, None]) + np.array(second) * m[:, None]; c = c * (1 - .3 * line(a if road else p[:, 1] - .0295, .0008))
    foam = np.array([.016, .016, .017]) * (1 + .5 * (noise(p, 700, 4) - .5))[:, None]; C = np.where((low > .5)[:, None], np.array(rim) * 1.0, C); scr = smooth(.985, 1., 1 - np.abs(fbm(np.stack([p[:, 0], p[:, 1] * .3, p[:, 2]], 1), 60, 2, 8) - .5) * 2); col = (C * (c * (1 - .06 * scr))[:, None]) * skin[:, None] + foam * (1 - skin[:, None]); col = col * (1 - .5 * edge)[:, None]
    return col, np.zeros(len(c)), np.where(skin > .5, np.where(low > .5, .55, .26 + .08 * fbm(p, 30, 2, 3) + .2 * scr) if road else np.where(low > .5, .6, .50 + .08 * fbm(p, 30, 2, 3)), .92), -.0006 * edge - .0004 * line(A[:, 1] - .0122, .0012)


def crate_(q, colour=(.035, .20, .17), trim=(.02, .02, .022), text="BAO\nBOLT", font="", ink=(.8, .76, .62), **k):
    p, n = q["A"][:, 4:7], q["n"]; w, h, d = q["piece"]["size"]; m = np.abs(p) / [w / 2, h / 2, d / 2]; face = np.argmax(m + [0, .02, 0], 1); col = np.tile(np.array(colour, float), (len(p), 1)); weave = np.sin(p[:, 0] * 2900) * np.sin((p[:, 1] + p[:, 2]) * 2900); cr = 1 - np.abs(fbm(p, 10, 2, 3) - .5) * 2; cr = smooth(.72, 1., cr); c = 1 + .13 * (fbm(p, 9, 3, 2) - .5) + .05 * weave - .03 * cr; H = .00010 * weave - .0007 * cr; ro = np.full(len(p), .60); lid = h / 2 - .052
    s = np.sort(np.stack([w / 2 - np.abs(p[:, 0]), h / 2 - np.abs(p[:, 1]), d / 2 - np.abs(p[:, 2])], 1), 1); e = np.hypot(np.maximum(s[:, 0], 0), np.maximum(s[:, 1], 0)); e = np.where(s[:, 1] < .03, s[:, 1], 9); b = smooth(.0085, .0072, e); col = col * (1 - b[:, None]) + np.array(trim) * b[:, None]; H += .0014 * b; st = stitches(e - .0105, p.sum(1), .0009, .0042); c = c * (1 + .25 * st)       # its edges are bound with tape
    z = np.where(face != 1, np.abs(p[:, 1] - lid), 9); t = z < .0062; col[t] = np.array(trim) * .7; tee = z < .0019; along = np.where(face == 0, p[:, 2], p[:, 0]); col[tee] = np.array([.20, .20, .20]) * (.5 + .8 * smooth(.3, .6, np.abs((along[tee] / .0034) % 1 - .5) * 2))[:, None]; H += .0012 * smooth(.0068, .0055, z); c = c * (1 - .35 * line(z - .0075, .0014))
    y = np.where(face != 1, np.abs(p[:, 1] + h * .335), 9); r = smooth(.0168, .0160, y); g = .52 + .06 * (((p[:, 0] + p[:, 1] + p[:, 2]) / .005 % 1 > .5) ^ ((p[:, 0] + p[:, 2] - p[:, 1]) / .005 % 1 > .5)); col = col * (1 - r[:, None]) + (g[:, None] * [1, 1.01, 1.03]) * r[:, None]; ro = np.where(r > .5, .36, ro); H += .0005 * r; c = c * (1 - .3 * line(y - .0172, .0012))
    if text:                                                                     # behind and on both sides
        T = words(text, font, 300, 1100, 900); T = gaussian_filter(T, 1.5); u = np.where(face == 2, p[:, 0], np.where(p[:, 0] > 0, p[:, 2], -p[:, 2]) * 1.0); v = p[:, 1] - .012; k_ = .30 / 1100; i, j = np.round((.5 * 900 - v / k_)).astype(int), np.round(.5 * 1100 + np.where(face == 2, u, u) / k_).astype(int); ok = (i >= 0) & (i < 900) & (j >= 0) & (j < 1100) & ((face == 2) & (p[:, 2] < 0) | (face == 0)); s_ = np.zeros(len(p)); s_[ok] = T[i[ok], j[ok]]; s_ = s_ * (1 - .45 * smooth(.62, .78, fbm(p, 60, 3, 12)) - .3 * cr); col = col * (1 - s_[:, None]) + np.array(ink) * s_[:, None]; ro = ro - .1 * s_
    dirt = smooth(.52, .8, fbm(p, 11, 4, 9)) * (.5 + .5 * smooth(.1, -.2, p[:, 1])); col = col * (1 - .28 * dirt)[:, None] * c[:, None]; return col, np.zeros(len(p)), np.clip(ro + .1 * dirt, 0, 1), H


# ------------------------------------------------------------------ made known to the rest

def hat(w, kind="cap", **k): return helmet(w, **k) if "model" in k else plain_hat(w, kind, **k)
def pressed(h, g, hats, line=.003): return plain_pressed(h, g, CAP if "model" in hats[0] else hats, line)


plain_hat, plain_pressed = things.hat, things.pressed
things.hat, things.pressed = hat, pressed
things.KIND |= dict(straps=straps, crate=crate)
paint.KIND |= dict(helmet=helmet_, crate=crate_)
bake.BUD0 |= dict(helmet=1900, crate=520); bake.BUD1 |= dict(helmet=300, crate=80); bake.BUD2 |= dict(helmet=44, crate=14)
for b, n in ((bake.PART0, 900), (bake.PART1, 130), (bake.PART2, 24)): b[9] = n

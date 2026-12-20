"""People on bicycles for the traffic: python rider.py <folder> [v ...]  writes cyclist.v<n>.l<k>.npz and cyclist.v<n>.wheel.l<k>.npz
python rider.py <folder> --export <public/assets/props>  puts them into the game: cyclist.v<n> with `wheels` (each hub twice, as cars have four) and `radius`, like car.v<n>
Built in the bicycle's frame (front +x) and turned at the end (front -Y). The wheels are a kind of their own, so that they can turn; the legs rest on the pedals."""
import json, sys
from pathlib import Path
import numpy as np
from kerb import Kerb, ell  # first: it sets the paths
from bicycle import KINDS, bicycle, wheel
from parts import rbox, rot
from surf import smax, smin

A = lambda *q: np.array(q, float)
LOOKS = [
    dict(bike=dict(kind="road", seed=11, col=(.62, .62, .63), rim="dark", crank=.45), build=1.0, top=(.045, .16, .30), band=(.55, .56, .55), legs=(.012, .013, .016), tight=1, shoe=(.55, .55, .53), helmet=(.80, .80, .78), skin=(.50, .31, .22), hair=(.05, .03, .02), glasses=1),
    dict(bike=dict(kind="city", seed=12, col=(.05, .16, .13), rim="steel", crank=5.6, crate=0), build=.97, top=(.50, .30, .05), legs=(.030, .045, .085), shoe=(.09, .05, .03), helmet=(.02, .02, .022), skin=(.30, .17, .10), hair=(.012, .010, .009), bag=(.05, .055, .06)),
    dict(bike=dict(kind="share", seed=13, col=(.045, .13, .36), rim="dark", crank=.05), build=.93, top=(.10, .10, .11), hood=1, legs=(.16, .14, .11), shoe=(.60, .58, .54), helmet=None, skin=(.46, .28, .19), hair=(.10, .055, .025), long=1, bag=(.22, .05, .04)),
    dict(bike=dict(kind="mtb", seed=14, col=(.03, .03, .035), rim="dark", crank=3.5), build=1.03, top=(.035, .037, .040), band=(.62, .70, .05), legs=(.050, .050, .052), shoe=(.02, .02, .022), helmet=(.45, .04, .035), skin=(.16, .085, .05), hair=(.012, .010, .009), box=(.05, .26, .20)),
]


def cap(P, a, b, ra, rb):
    h = np.clip(((P - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(P - a - h[..., None] * (b - a), axis=-1) - (ra + (rb - ra) * h)


def bend(a, b, l1, l2, pole):
    """the joint between two bones that reach from a to b, on the side of `pole`"""
    d = b - a; L = min(np.linalg.norm(d), (l1 + l2) * .995); d = d / np.linalg.norm(d)
    x = (l1 ** 2 - l2 ** 2 + L ** 2) / (2 * L)
    p = pole - d * (pole @ d); p /= np.linalg.norm(p)
    return a + d * x + p * np.sqrt(max(l1 ** 2 - x ** 2, 0)), a + d * L


class Pose:
    def __init__(self, k):
        b, u = KINDS[k["bike"]["kind"]], k["build"]
        bb, st, ht, hb = (A(q[0], 0, q[1]) for q in (b["bb"], b["seat"], *b["head"]))
        w = (st - bb) / np.linalg.norm(st - bb)
        top = st + w * b["post"]
        d = (ht - hb) / np.linalg.norm(ht - hb)
        self.hips = top + [-.035, 0, .125]
        c = ht + d * (.055 if b["bar"] != "swept" else .10) + [dict(drop=.095, flat=.060, swept=.035)[b["bar"]], 0, .010]
        self.hand = [c + dict(drop=A(.105, s * .212, .030), flat=A(-.015, s * .265, .032), swept=A(-.145, s * .262, .040))[b["bar"]] for s in (-1, 1)]
        T, l1, l2 = .475 * u, .290 * u, .255 * u
        want = .93 * (l1 + l2)
        best = min(np.radians(np.arange(4, 62, 1.)), key=lambda a: abs(np.linalg.norm(self.hips + T * A(np.sin(a), 0, np.cos(a)) + [0, .185 * u, 0] - self.hand[1]) - want))
        self.lean, self.u = best, u
        self.dir = A(np.sin(best), 0, np.cos(best))
        self.back = A(-np.cos(best), 0, np.sin(best))
        self.sh = self.hips + T * self.dir
        self.arms, self.legs = [], []
        for i, s in enumerate((-1, 1)):
            a = self.sh + [0, s * .185 * u, 0]
            e, h = bend(a, self.hand[i], l1, l2, A(-.35, s * .75, -.55))
            self.arms.append((a, e, h))
            t = k["bike"]["crank"]
            ped = bb + [np.cos(t) * .170 * s, s * .116, np.sin(t) * .170 * s]
            tilt = .10 + .30 * max(0, -np.sin(t) * s)
            ankle = ped + A(-.105 * np.cos(tilt), -.004 * s, .075 + .105 * np.sin(tilt) + .012)
            hj = self.hips + [0.01, s * .088 * u, -.02]
            kn, an = bend(hj, ankle, .440 * u, .430 * u, A(1, s * .10, .2))
            self.legs.append((hj, kn, an, ped, tilt))
        n = .10 if best > .5 else .085
        self.neck = self.sh + self.dir * .045 * u
        self.head = self.neck + A(.045 + .05 * np.sin(best), 0, .160 * u)


def rider(m, k):
    p = Pose(k); u, D, B = p.u, p.dir, p.back
    H, S = p.hips, p.sh
    loose = 0 if k.get("tight") else 1
    fold = lambda P, a, q=1.: a * np.sin(q * (44 * P[..., 2] + 34 * P[..., 0]) + 3.1 * np.sin(17 * P[..., 1] + 11 * P[..., 0])) * (.5 + .5 * np.sin(9 * P[..., 2] - 13 * P[..., 1] + 1.7))
    white = lambda c: np.asarray(c, float) / .75
    q = k["bike"]["seed"]

    def top_(P):
        mid = H + (S - H) * .5 + B * .035
        d = cap(P, H + D * .05, mid, .125 * u + .008 * loose, .132 * u + .010 * loose)
        for s in (-1, 1):  # chest and shoulder blades
            d = smin(d, cap(P, mid + [0, s * .035, 0], S - D * .10 + [0, s * .060 * u, 0], .105 * u, .098 * u), .06)
        d = smin(d, cap(P, S + [0, -.150 * u, 0] - D * .015, S + [0, .150 * u, 0] - D * .015, .062 * u, .062 * u), .07)
        d = smin(d, cap(P, S, p.neck + D * .02, .068 * u, .058 * u), .04)
        for a, e, h in p.arms:
            w = e + (h - e) * .80
            d = smin(d, cap(P, a, e, .056 * u + .006 * loose, .044 * u + .006 * loose), .045)
            d = smin(d, cap(P, e, w, .044 * u + .005 * loose, .032 * u + .005 * loose), .020)
        r = np.linalg.norm(P - (H + D * .10 + D * .05), axis=-1)
        d = d + fold(P, .0045 if loose else .0014) + fold(P + .7, .0022 if loose else .0006, 2.1)
        hem = (P - H) @ D - (-.045 if loose else -.02)
        d = smax(d, -hem, .012)
        if k.get("hood"):
            d = smin(d, ell(P, p.neck + B * .085 + D * .015, (.085, .105, .070)), .035)
        return d

    def legs_(P):
        d = cap(P, H + [0, -.055 * u, -.005], H + [0, .055 * u, -.005], .118 * u, .118 * u)
        for (hj, kn, an, ped, tl), s in zip(p.legs, (-1, 1)):
            g = .008 * loose
            d = smin(d, cap(P, hj, kn, .088 * u + g * .6, .058 * u + g), .05)
            ca = kn + (an - kn) * .30 + (an - kn)[[2, 1, 0]] * [.035, 0, -.035]
            d = smin(d, cap(P, kn, an + (kn - an) * .10, .054 * u + g, .036 * u + g * 1.6), .018)
            d = smin(d, ell(rot(P, "y", 0) if False else P, kn + (an - kn) * .30 + A(-.022, 0, 0), (.050 * u, .050 * u, .105 * u)), .04)
        return d + fold(P + 2.3, .0050 if loose else .0010) + fold(P + .4, .0025 if loose else .0004, 2.3)

    def shoe(i):
        hj, kn, an, ped, tl = p.legs[i]
        o = ped + A(-.045, 0, .012)
        R = lambda P: rot(P - o, "y", -np.degrees(tl)) if False else P - o

        def fn(P):
            Q = P - o
            c, s = np.cos(tl), np.sin(tl)
            x, z = Q[..., 0] * c - Q[..., 2] * s, Q[..., 0] * s + Q[..., 2] * c
            w = np.interp(x, (-.13, -.05, .06, .13), (.032, .034, .046, .030))
            h = np.interp(x, (-.13, -.07, -.02, .06, .13), (.075, .080, .062, .042, .024))
            d = smax(smax(np.abs(Q[..., 1]) - w, np.abs(x) - .132, .035), smax(z - h, -z, .016), .018)
            return smin(d, cap(np.stack([x, Q[..., 1], z], -1), A(-.085, 0, .06), A(-.080, 0, .105), .036, .036), .02)
        return fn, o
    hd, F = p.head, u

    def skin_(P):
        Q = (P - hd) / F
        d = ell(Q, (-.004, 0, .020), (.098, .076, .100))
        d = smin(d, ell(Q, (.018, 0, -.058), (.066, .054, .060)), .040)            # jaw
        d = smin(d, ell(Q, (.066, 0, -.094), (.018, .022, .014)), .025)             # chin
        d = smin(d, ell(Q, (.076, 0, .034), (.020, .050, .012)), .020)              # brow
        d = smin(d, cap(Q, A(.086, 0, .016), A(.103, 0, -.020), .0065, .0105), .014)  # nose
        for s in (-1, 1):
            d = smin(d, ell(Q, (.097, s * .009, -.024), (.008, .006, .006)), .006)
            d = smax(d, -ell(Q, (.101, s * .031, .010), (.016, .018, .011)), .016)
            d = smin(d, ell(Q, (.076, s * .030, .008), (.011, .012, .010)), .003)   # the eye behind its lids
            d = smin(d, ell(Q, (.056, s * .043, -.026), (.020, .018, .018)), .030)  # cheek
            d = smin(d, ell(Q, (-.012, s * .079, -.012), (.016, .007, .029)), .006)
        d = smin(d, ell(Q, (.079, 0, -.053), (.0085, .022, .0048)), .008); d = smin(d, ell(Q, (.077, 0, -.064), (.0090, .020, .0055)), .008)  # lips
        d = d * F
        d = smin(d, cap(P, p.neck - D * .02, hd + A(-.018, 0, -.055), .053 * F, .050 * F), .025)
        for i, (a, e, h) in enumerate(p.arms):
            s = (-1, 1)[i]
            w = e + (h - e) * .78
            d = np.minimum(d, cap(P, w, h - (h - e) * .16, .028 * F, .027 * F))
            d = smin(d, ell(P, h + [0, 0, .006], (.048, .040, .026)), .018)
            for j in range(4):
                o = h + A(.030 - .020 * j if p.lean < .55 else .030, s * (.018 - 0 * j), -.004)
            d = smin(d, cap(P, h + A(.034, -s * .030, .000), h + A(.036, s * .030, -.002), .015, .013), .012)  # fingers round the grip
            d = smin(d, cap(P, h + A(.036, -s * .028, -.004), h + A(.012, s * .026, -.030), .013, .011), .010)
        return d

    def hair(P):
        Q = (P - hd) / F
        d = ell(Q, (-.014, 0, .026), (.106, .086, .106))
        d = smax(d, (Q[..., 0] - .050) + .75 * np.clip(.055 - Q[..., 2], -.1, .3), .02)
        d = d + .0025 * np.sin(120 * Q[..., 1] + 30 * Q[..., 2]) * np.sin(23 * Q[..., 0] + 5)
        if k.get("long"):
            d = smin(d, cap(Q, A(-.075, 0, -.02), A(-.120, 0, -.200), .062, .030), .05)
            d = smin(d, cap(Q, A(-.050, 0, -.06), A(-.080, 0, -.15), .070, .040), .04)
        return smax(d, -(Q[..., 2] + (.24 if k.get("long") else .062)), .015) * F

    def lid(P):
        Q = (P - hd - A(-.006, 0, .046) * F) / F
        z = Q[..., 2] + .10 * Q[..., 0]
        d = ell(Q, (-.008, 0, .010), (.130, .098, .097))
        d = smax(d, -(z + .022 + .30 * np.clip(-Q[..., 0] - .03, 0, .1) * -1), .012)
        for y in (-.062, -.032, 0, .032, .062):  # openings from front to back
            for x0, x1 in ((.012, .088 - abs(y) * .3), (-.098 + abs(y) * .4, -.022)):
                e = np.abs(Q[..., 1] - y * (1 - 2.2 * np.abs(Q[..., 0]) ** 1.5 * 4)) - (.0085 if y else .0070)
                d = smax(d, -smax(smax(e, np.abs(Q[..., 0] - (x0 + x1) / 2) - (x1 - x0) / 2, .010), .035 - Q[..., 2], .004), .005)
        return smax(d, -ell(Q, (-.008, 0, .002), (.112, .086, .086)), .004) * F
    lo, hi = np.minimum(H, S) - [.30, .42, .25], np.maximum(H, S) + [.62, .42, .28]
    m.solid("top", None, top_, lo, hi, .0125, .0011, sw="rubber" if False else "white", col=white(k["top"]), nw=.02)
    L = np.array([x for l in p.legs for x in l[:3]])
    m.solid("legs", None, legs_, L.min(0) - .14, L.max(0) + .14, .0125, .0011, sw="white", col=white(k["legs"]), nw=.02)
    for i in (0, 1):
        fn, o = shoe(i)
        m.solid("shoe", None, fn, o - [.17, .07, .08], o + [.17, .07, .16], .0075, .0008, sw="white", col=white(k["shoe"]), nw=.02)
        if m.lod == 0:
            t = p.legs[i][4]
            m.solid("sole", None, lambda P: smax(fn(P) - .003, (P - o)[..., 0] * np.sin(t) + (P - o)[..., 2] * np.cos(t) - .010, .002), o - [.18, .07, .09], o + [.18, .07, .09], .006, .0008, sw="white", col=(.75, .75, .72) if sum(k["shoe"]) < 1 else (.9, .9, .88), nw=.02)
    K = np.array([hd, p.neck, *p.hand])
    m.solid("skin", None, skin_, K.min(0) - [.24, .10, .10], K.max(0) + [.16, .10, .17], .0075 if m.lod == 0 else .0085, .0007, sw="white", col=white(k["skin"]), nw=.03)
    m.solid("hair", None, hair, hd - [.22, .12, .30], hd + [.14, .12, .16], .0065, .0007, sw="white", col=white(k["hair"]), nw=.02)
    if k["helmet"]:
        m.solid("helmet", None, lid, hd - [.17, .13, .05], hd + [.16, .13, .19], .0046, .0005, sw="white", col=white(k["helmet"]), nw=.03)
        if m.lod == 0:
            for s in (-1, 1):
                m.tube("strap", [hd + A(.02, s * .090, .055) * F, hd + A(.018, s * .078, -.05) * F, hd + A(.045, s * .030, -.112) * F], .0035, (4, 3, 3), sw="black")
    if k.get("glasses") and m.lod < 2:
        for s in (-1, 1):
            m.solid("glasses", None, lambda P: smax(np.abs(ell((P - hd) / F, (-.004, 0, .004), (.112, .078, .110))) - .0016, smax(np.abs((P - hd)[..., 1] - s * .034) - .029, np.abs((P - hd)[..., 2] - .008) - .019, .012), .002), hd + [.03, min(0, s * .08), -.03], hd + [.13, max(0, s * .08), .05], .0045, .0004, sw="lens", nw=.02)
    if k.get("bag"):
        o = H + (S - H) * .56 + B * .235
        m.solid("bag", None, lambda P: smax(smax(np.abs((P - o) @ D) - .225, np.abs(P[..., 1]) - .150, .06), np.abs((P - o) @ B) - .085 + .05 * np.clip((P - o) @ D, 0, .3), .05) + fold(P, .003), o - .36, o + .36, .012, .0011, sw="white", col=white(k["bag"]), nw=.02)
        if m.lod < 2:
            for s in (-1, 1):
                t = [o + D * .17 + A(0, s * .09, 0) - B * .05, S + A(0, s * .095 * u, 0) + B * .07, S + A(.03, s * .098 * u, .0) + D * .055, S - D * .12 + A(0, s * .10 * u, 0) - B * .115, H + D * .13 + A(0, s * .125 * u, 0) - B * .09, o - D * .16 + A(0, s * .11, 0) - B * .05]
                m.tube("strap", smooth(t, m.seg(18, 9, 5)), .012, (6, 4, 3), sw="black")
    if k.get("box"):  # somebody who brings dinner
        o = H + (S - H) * .62 + B * .33
        Rm = np.stack([-B, A(0, 1, 0), D])
        m.solid("box", None, lambda P: rbox((P - o) @ Rm.T, (0, 0, .03), (.185, .205, .215), .022) + .0016 * (np.abs(((P - o) @ Rm.T)[..., 2] - .17) < .004), o - .45, o + .45, .015, .0008, sw="white", col=white(k["box"]), nw=.04)
        for s in (-1, 1):
            t = [o + D * .15 + A(0, s * .10, 0) - B * .15, S + A(0, s * .095 * u, 0) + B * .07, S + A(.03, s * .098 * u, 0) + D * .055, S - D * .12 + A(0, s * .10 * u, 0) - B * .115, H + D * .15 + A(0, s * .125 * u, 0) - B * .09, o - D * .12 + A(0, s * .11, 0) - B * .15]
            m.tube("strap", smooth(t, m.seg(18, 9, 5)), .012, (6, 4, 3), sw="black")
    if k.get("band") and m.lod == 0:  # a reflecting stripe round the chest
        z0 = .62
        m.solid("band", None, lambda P: smax(top_(P) - .0022, np.abs((P - H) @ D - .475 * u * z0) - .024, .001), lo, hi, .0065, .0007, sw="mirror", col=white(k["band"]) * .8, nw=.02)


def smooth(p, n):
    """a soft curve through points"""
    p = np.array(p, float)
    e = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for t in np.linspace(0, len(p) - 1 - 1e-6, n):
        i = int(t); f = t - i
        a, b, c, d = e[i:i + 4]
        out.append(.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f ** 3))
    return np.array(out)


def turned(m, x0):
    """front from +x to -Y, the middle between the axles to the origin"""
    for i, q in enumerate(m.out):
        v, n = (rot(np.asarray(z, float), "z", -90) for z in (q[2] - A(x0, 0, 0), q[4]))
        m.out[i] = (*q[:2], v, q[3], n, *q[5:])


def export(src, out):
    import glb
    from kerb_export import MATERIALS, part
    kinds = {}
    for i in range(len(LOOKS)):
        n, J = f"cyclist.v{i}", json.loads((src / f"cyclist.v{i}.json").read_text())
        body = [(f"{n}.l{k}", part(src / f"{n}.l{k}.npz")) for k in (0, 1, 2)]
        wh = [(f"{n}.wheel.l{k}", part(src / f"{n}.wheel.l{k}.npz")) for k in (0, 1)]
        size, gz = glb.write(out / f"{n}.glb", body + wh)
        kinds[n] = glb.entry(f"{n}.glb", body, wheels=[[round(x, 4) for x in h] for h in J["hubs"]], radius=J["radius"])
        e, R = kinds[n], J["radius"]  # the size with its wheels
        for q, f in (("max", max), ("min", min)):
            e[q][2] = round(f(e[q][2], f(h[2] for h in J["hubs"]) + (R if f is max else -R)), 4)
        e["min"][1] = 0
        e["size"] = [round(b - a, 3) for a, b in zip(e["min"], e["max"])]
        kinds[n + ".wheel"] = glb.entry(f"{n}.glb", wh)
        print(n, [l["tris"] for l in kinds[n]["lods"]], kinds[n]["size"], f"{size / 1e6:.2f} MB")
    slots = {s for e in kinds.values() for l in e["lods"] for s in l["slots"]}
    glb.publish(out, "cyclists", kinds, None, {m: MATERIALS[m] for m in slots})


if __name__ == "__main__":
    if "--export" in sys.argv:
        sys.exit(export(Path(sys.argv[1]), Path(sys.argv[3])))
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for i, k in enumerate(LOOKS):
        if len(sys.argv) > 2 and str(i) not in sys.argv[2:]:
            continue
        b = KINDS[k["bike"]["kind"]]; x0 = (b["rear"] + b["front"]) / 2
        n = []
        for lod in (0, 1, 2):
            m = Kerb(dict(seed=600 + i, h=2., lean=0), lod)
            bicycle(m, dict(k["bike"], nowheels=lod < 2)); rider(m, k); turned(m, x0)
            info = m.save(out / f"cyclist.v{i}.l{lod}.npz")
            n.append(sum(a for a, _ in info.values()))
            if lod == 0:
                print({a: c for a, (c, _) in sorted(info.items(), key=lambda t: -t[1][0])[:12]})
            if lod < 2:
                w = Kerb(dict(seed=600 + i, h=2., lean=0), lod)
                wheel(w, 0, b["R"], b["tyre"], k["bike"]["rim"], .030)
                w.out = [(*q[:2], np.asarray(q[2], float) - A(0, 0, b["R"]), *q[3:]) for q in w.out]
                turned(w, 0); w.save(out / f"cyclist.v{i}.wheel.l{lod}.npz")
        (out / f"cyclist.v{i}.json").write_text(json.dumps(dict(radius=b["R"], hubs=[[0, b["R"], b["front"] - x0]] * 2 + [[0, b["R"], b["rear"] - x0]] * 2)))
        print(f"cyclist.v{i}", n, flush=True)

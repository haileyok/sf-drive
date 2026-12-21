"""The crowns of tools/crowns.mjs, each form against LOD1.
crowns.py <folder> <time> l1 <form>...    brightness y, saturation s, contrast c (fine: f), linear colour, brightness of the darkest fifth, the middle, the brightest fifth and twentieth, share of the
                                          outline covered; by how the sun stands. The first form in numbers, the others in % of it. SUN = azimuth of the sun in degrees for other times than low and noon
crowns.py <folder> -k <form> [time]...    per kind: linear colour of LOD1 divided by this form's, inside the outline and without the brightest 3 % (sky in the gaps): numbers for TONES in farTrees.ts"""
import json, math, os, sys
from collections import defaultdict
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, minimum_filter

Y = np.array([.2126, .7152, .0722])
YAWS = [int(y) for y in os.environ.get("YAWS", "0,90,180,270").split(",")]
load = lambda p: np.asarray(Image.open(p).convert("RGB")).astype(float) / 255
linear = lambda x: np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def numbers(a, m):
    y = a @ Y
    hi, lo, fine = a.max(-1), a.min(-1), y - gaussian_filter(y, 2.5)
    return np.array([y[m].mean() * 255, ((hi - lo) / np.maximum(hi, 1e-3))[m].mean(), y[m].std() / y[m].mean(), fine[m].std() / y[m].mean(),
                     *(linear(a)[m].mean(0) * 100), *np.percentile(y[m] * 255, [20, 50, 80, 95])])


def sun(D, t, forms):
    S = math.radians(float(os.environ.get("SUN", {"low": 238, "noon": 185}.get(t, 0))))
    rows = defaultdict(list)
    for yaw in YAWS:
        none = load(f"{D}/{t}{yaw}_none.png")
        I = {f: load(f"{D}/{t}{yaw}_{f}.png") for f in forms}
        M = {f: np.abs(I[f] - none).max(-1) > .06 for f in forms}
        for key, d, x, top, b, r, az in json.load(open(f"{D}/{t}{yaw}.json")):
            if d > 400 or x - r < 0 or x + r > none.shape[1]:
                continue
            s = np.s_[max(0, top):b, max(0, x - r):x + r]
            m = np.all([M[f][s] for f in forms], 0)
            if m.sum() < 200:
                continue
            a = abs((az - S + math.pi) % (2 * math.pi) - math.pi)
            q = ([numbers(I[f][s], m) for f in forms], [M[f][s].mean() for f in forms])
            for k in ("all", "1 back lit" if a < .9 else "3 front lit" if a > 2.24 else "2 side lit"):
                rows[k].append(q)
    print(f"{'':14s} n   " + "  | ".join(f"{f:62s}" for f in forms))
    for k in sorted(rows):
        o = []
        for i in range(len(forms)):
            q, c = np.mean([v[0][i] for v in rows[k]], 0), np.mean([v[1][i] for v in rows[k]])
            if i == 0:
                base = q
                o.append("y%3.0f s%.2f c%.2f f%.2f rgb %.1f %.1f %.1f p %3.0f %3.0f %3.0f %3.0f cov %.2f" % (*q, c))
            else:
                o.append("y%+3.0f s%+3.0f c%+3.0f f%+3.0f rgb %+3.0f %+3.0f %+3.0f p %+3.0f %+3.0f %+3.0f %+3.0f%% cov %.2f" % (*((q / base - 1) * 100), c))
        print(f"{k:14s}{len(rows[k]):3d}  " + " | ".join(o))


def kinds(D, form, times):
    rows = defaultdict(lambda: defaultdict(list))
    for t in times:
        for yaw in YAWS:
            none, near, far = (load(f"{D}/{t}{yaw}_{q}.png") for q in ("none", "l1", form))
            inside = minimum_filter((np.abs(near - none).max(-1) > .06) & (np.abs(far - none).max(-1) > .06), 5)
            for key, d, x, top, b, r, az in json.load(open(f"{D}/{t}{yaw}.json")):
                if x - r < 0 or x + r > none.shape[1]:
                    continue
                s = np.s_[max(0, top):max(1, int(b - .12 * (b - top))), x - r:x + r]
                w = inside[s]
                if w.sum() < 80:
                    continue
                v = []
                for p in (near, far):
                    c = linear(p[s][w])
                    y = c @ Y
                    v.append(c[y < np.quantile(y, .97)].mean(0))
                rows[key.split(".")[0]][t].append(v)
    total = []
    for k in sorted(rows):
        o, ratio = [], []
        for t in rows[k]:
            a, c = np.mean(rows[k][t], 0)
            ratio.append(a / c)
            o.append("%s %5.2f %5.2f %5.2f : %.2f %.2f %.2f" % (t, *(a * 100), *(a / c)))
        r = np.exp(np.mean(np.log(ratio), 0))
        total.append(r)
        print(f"  {k}: [{r[0]:.2f}, {r[1]:.2f}, {r[2]:.2f}],".ljust(46), "//", len(rows[k][times[0]]), " | ".join(o))
    print("mean of the kinds %.2f %.2f %.2f" % tuple(np.exp(np.mean(np.log(total), 0))))


D, t, *rest = sys.argv[1:]
if t == "-k":
    kinds(D, rest[0], rest[1:] or ["low", "noon"])
else:
    sun(D, t, rest)

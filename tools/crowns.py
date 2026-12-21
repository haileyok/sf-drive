"""The crowns of tools/crowns.mjs, each form against LOD1.
crowns.py <folder> <time> l1 <form>...    brightness y, saturation s, contrast c (fine: f), linear colour, brightness of the darkest fifth, the middle, the brightest fifth and twentieth, share of the
                                          outline covered; by how the sun stands. The first form in numbers, the others in % of it. SUN = azimuth of the sun in degrees for other times than low and noon
crowns.py <folder> -k <form> [time]...    per kind: linear colour of LOD1 divided by this form's, inside the outline, only where no sky shows through
crowns.py <folder> -w <form> <old farTones.ts> <new farTones.ts or -> [time]...    after LOOKS=0,1,2,3: the same per look, times what the old table held; writes the new one
crowns.py <folder> -d <old farTones.ts> <new farTones.ts or -> [time]...    the same with LOOKS=0,1,2,3 FORMS="none|l1|far:2,.2,.5,.5,0|far:2,.2,.5,.5,1|far:2,.2,.5,.5,3": first how far each
                                          kind's leaves face all ways (loose), so that the light lies on the crown as it does near by, then every look's brightness with that"""
import json, math, os, re, sys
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


def leaves(p, ground):
    """The colour of the leaves alone: thin crowns let the sky through, and a pixel that is half sky says nothing about them. Both linear, (n, 3)."""
    c = np.median(p, 0)
    keep = np.ones(len(p), bool)
    for _ in range(4):
        d = ground - c
        cover = ((ground - p) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9)
        keep = (cover > .85) | (np.abs(d @ Y) < .35 * (c @ Y))     # where what lies behind is as bright as the leaves it does no harm
        if keep.sum() < 40:
            return None
        c = np.median(p[keep], 0)
    y = p[keep] @ Y
    return p[keep][y <= np.quantile(y, .97)].mean(0)


AZIMUTH = {"low": 240, "noon": 186, "morning": 130}


def ratios(D, form, times, rounds, key_of):
    """Linear colour inside the outline, near form and this form: {kind or look: {time: [[near, far], ...]}}"""
    rows = defaultdict(lambda: defaultdict(list))
    for t in times:
        for yaw in YAWS:
            none = load(f"{D}/{t}{yaw}_none.png")
            for b in rounds:
                near, far = (load(f"{D}/{t}{yaw}{b}_{q}.png") for q in ("l1", form))
                inside = minimum_filter((np.abs(near - none).max(-1) > .06) & (np.abs(far - none).max(-1) > .06), 5)
                for key, d, x, top, bottom, r, az in json.load(open(f"{D}/{t}{yaw}{b}.json")):
                    if x - r < 0 or x + r > none.shape[1]:
                        continue
                    s = np.s_[max(0, top):max(1, int(bottom - .12 * (bottom - top))), x - r:x + r]
                    w = inside[s]
                    if w.sum() < 80:
                        continue
                    v = [leaves(linear(p[s][w]), linear(none[s][w])) for p in (near, far)]
                    if v[0] is not None and v[1] is not None:
                        rows[key_of(key)][t].append(v)
    return rows


def kinds(D, form, times):
    rows, total = ratios(D, form, times, [""], lambda k: k.split(".")[0]), []
    for k in sorted(rows):
        o, ratio = [], []
        for t in rows[k]:
            a, c = np.mean(rows[k][t], 0)
            ratio.append(a / c)
            o.append("%s %5.2f %5.2f %5.2f : %.2f %.2f %.2f" % (t, *(a * 100), *(a / c)))
        r = np.exp(np.mean(np.log(ratio), 0))
        total.append(r)
        print(f"{k:18s}{len(next(iter(rows[k].values()))):2d}  %.2f %.2f %.2f  " % tuple(r), " | ".join(o))
    print("mean of the kinds %.2f %.2f %.2f" % tuple(np.exp(np.mean(np.log(total), 0))))


def unlike(D, t, yaw, b, forms):
    """How unlike LOD1 the light lies on each crown: (look, form, rms of the log ratio inside it, blurred to an eighth of it; how far it stands towards the sun; the ratio's mean)"""
    none, near = load(f"{D}/{t}{yaw}_none.png"), load(f"{D}/{t}{yaw}{b}_l1.png")
    F = [load(f"{D}/{t}{yaw}{b}_{f}.png") for f in forms]
    m = minimum_filter(np.all([np.abs(v - none).max(-1) > .06 for v in (near, *F)], 0), 3)
    a, F = linear(near) @ Y, [linear(v) @ Y for v in F]
    for key, d, x, top, bottom, r, az in json.load(open(f"{D}/{t}{yaw}{b}.json")):
        if x - r < 0 or x + r > none.shape[1]:
            continue
        s = np.s_[max(0, top):max(1, int(bottom - .12 * (bottom - top))), x - r:x + r]
        w = m[s].astype(float)
        if w.sum() < 150:
            continue
        g, k = max(1.5, r / 4), w > 0
        den = gaussian_filter(w, g)
        soft = lambda v: np.log(np.maximum(gaussian_filter(v[s] * w, g)[k] / den[k], 1e-5))
        u = soft(a)
        for f, v in enumerate(F):
            q = u - soft(v)
            yield key, f, q.std(), .5 + .5 * math.cos(az - math.radians(AZIMUTH[t])), q.mean()


def loose(D, times, rounds):
    """-> {kind: how far its leaves face all ways}, and the rows as if the pictures had been taken with that"""
    forms, R = ["s2", "s3", "s4"], defaultdict(list)
    for t in times:
        for yaw in YAWS:
            for b in rounds:
                for key, f, *v in unlike(D, t, yaw, b, forms):
                    R[key.split(".")[0], f].append(v)
    P, got, rows = [ratios(D, f, times, rounds, lambda k: k) for f in forms], {}, defaultdict(dict)
    for kind in sorted({k for k, _ in R}):
        e = []
        for f in range(3):
            v = np.array(R[kind, f])
            slope = np.polyfit(v[:, 1], v[:, 2], 1)[0] if len(v) > 5 and np.ptp(v[:, 1]) > .4 else 0
            e.append((v[:, 0] ** 2).mean() + (slope * v[:, 1].std()) ** 2)
        a, b = (e[0] + e[2]) / 2 - e[1], (e[2] - e[0]) / 2            # the least of a parabola through the three
        x = float(np.clip(1 - b / (2 * a), 0, 2)) if a > 1e-6 else float(2 * np.argmin(e[::2]))
        i, w = min(int(x), 1), x - min(int(x), 1)
        got[kind] = round(float(np.interp(x, [0, 1, 2], [0, 1, 3])), 2)
        print(f"{kind:18s} unlike by %.3f %.3f %.3f with 0, 1, 3 -> {got[kind]}" % tuple(np.sqrt(e)))
        for k in [k for k in P[0] if k.split(".")[0] == kind]:
            for t in P[0][k]:
                if all(t in q.get(k, {}) and len(q[k][t]) == len(P[0][k][t]) for q in P):
                    rows[k][t] = [[a_[0], np.exp((1 - w) * np.log(np.maximum(b_[1], 1e-6)) + w * np.log(np.maximum(c_[1], 1e-6)))] for a_, b_, c_ in zip(P[0][k][t], P[i][k][t], P[i + 1][k][t])]
    return got, rows


def write(D, form, times, old, out):
    """The table farTones.ts: every look's brightness and its kind's hue, times what the table held when the pictures were taken."""
    rounds = [f"b{b}" for b in range(9) if os.path.exists(f"{D}/{times[0]}{YAWS[0]}b{b}_l1.png")]
    was = json.loads(re.search(r"= (\{.*\});", open(old).read(), re.S).group(1)) if os.path.exists(old) else {}
    turn, rows = loose(D, times, rounds) if form is None else ({f: q.get("loose", 0) for f, q in was.items()}, ratios(D, form, times, rounds, lambda k: k))
    light, hue = {}, defaultdict(list)
    for k, v in rows.items():
        r = np.exp(np.mean([np.log(np.mean([a for a, _ in q], 0) / np.mean([c for _, c in q], 0)) for q in v.values()], 0))
        y = np.exp(np.mean([np.log((np.mean([a for a, _ in q], 0) @ Y) / (np.mean([c for _, c in q], 0) @ Y)) for q in v.values()]))
        light[k] = y
        hue[k.split(".")[0]].append(r / y)
    o, spread = {}, []
    for f in sorted(hue):
        h = np.exp(np.mean(np.log(hue[f]), 0))
        h[2] **= .6                                               # part of the blue that is too much is sky in the gaps, not the leaves'
        n = max(int(k.split(".v")[1]) for k in light if k.startswith(f + ".")) + 1
        a = was.get(f, {"hue": [1, 1, 1], "looks": [], "mean": 1})
        seen = [light[k] for k in light if k.startswith(f + ".")]
        again = math.exp(np.mean(np.log(seen)))
        mean = again * a["mean"]                                  # for looks that were never seen
        n = max(n, len(a["looks"]))
        L = [light.get(f"{f}.v{i}") for i in range(n)]
        spread += [abs(math.log(v)) for v in L if v]
        b = a["looks"] + [None] * (n - len(a["looks"]))
        clip = lambda v: round(float(min(2.6, max(.45, v))), 2)
        o[f] = {"hue": [round(float(x * y), 2) for x, y in zip(h, a["hue"])], "mean": clip(mean), "loose": turn.get(f, 0), "looks": [clip((v or again) * w if w else v * a["mean"] if v else mean) for v, w in zip(L, b)]}
        print(f"{f:18s} hue %.2f %.2f %.2f  " % tuple(h), " ".join("%.2f" % v if v else "-" for v in L))
    print(len(light), "looks, off by %.0f %% in the middle, %.0f %% for the worst tenth" % ((math.exp(np.median(spread)) - 1) * 100, (math.exp(np.quantile(spread, .9)) - 1) * 100))
    o = dict(sorted({**was, **o}.items()))                         # kinds that weren't in the pictures keep theirs
    if out:
        lines = ",\n".join(f'  "{f}": {json.dumps(v)}' for f, v in o.items())
        open(out, "w").write("/** What the far pictures of each look (v0, v1, ...) lack of the light of its LOD1, and each kind of its hue; loose: how far its leaves face all ways, see looseOf. Written by tools/crowns.py -d, measure again after new trees. */\n"
                             "export const TONES: Record<string, { hue: number[]; mean: number; loose?: number; looks: number[] }> = {\n" + lines + "\n};\n")


D, t, *rest = sys.argv[1:]
if t == "-k":
    kinds(D, rest[0], rest[1:] or ["low", "noon"])
elif t == "-d":
    write(D, None, rest[2:] or ["low", "morning"], rest[0], None if rest[1] == "-" else rest[1])
elif t == "-w":
    write(D, rest[0], rest[3:] or ["low", "noon"], rest[1], None if rest[2] == "-" else rest[2])
else:
    sun(D, t, rest)

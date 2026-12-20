"""check.py <folder>: are the files as docs/PEOPLE.md says? Every corner in its box, bones and weights in order, triangles the right way round, matrices without stretch, soles that don't slide."""
import json, sys
import numpy as np

d = sys.argv[1]; P = json.load(open(d + "/people.json")); bad = 0
m = np.fromfile(d + "/" + P["files"]["moves"], "<f2").astype(float).reshape(P["bodies"], P["moments"], 24, 3, 4)
D = np.dtype([("p", "<u2", 3), ("n", "u1", 2), ("uv", "<u2", 2), ("b", "<u4")])


def say(ok, *t):
    global bad
    bad += not ok; print("  ok  " if ok else "  BAD ", *t)


def look(V, T, name, most, body):
    p = V["p"] / 65535 * 2.2 - [1.1, .1, 1.1]; w = V["b"]; b0, b1, b2, part, w1, w2 = w & 31, w >> 5 & 31, w >> 10 & 31, w >> 15 & 15, (w >> 19 & 127).astype(int), (w >> 26).astype(int); w0 = 127 - w1 - w2
    say(len(T) <= most and T.max() < len(V), name, len(V), "corners", len(T), "triangles")
    say((w0 >= w1).all() and (w1 >= w2).all() and max(b0.max(), b1.max(), b2.max()) < 24 and part.max() < 9, "   parts", sorted(set(part.tolist())), "height %.3f..%.3f" % (p[:, 1].min(), p[:, 1].max()), "width %.2f" % np.ptp(p[:, 0]))
    o = V["n"] / 255. * 2 - 1; y = 1 - np.abs(o).sum(1); f = (1 - np.abs(o[:, ::-1])) * np.where(o >= 0, 1, -1); q = np.where(y[:, None] < 0, f, o); n = np.stack([q[:, 0], y, q[:, 1]], 1)
    c = np.cross(p[T[:, 1]] - p[T[:, 0]], p[T[:, 2]] - p[T[:, 0]]); s = (c * n[T].sum(1)).sum(1); say((s < 0).mean() > .93, "   %.1f%% of the triangles look the way of their normals" % ((s < 0).mean() * 100))
    W = np.zeros((len(V), 24)); i = np.arange(len(V)); np.add.at(W, (i, b0), w0 / 127); np.add.at(W, (i, b1), w1 / 127); np.add.at(W, (i, b2), w2 / 127); shoe = part == 5
    if not shoe.any(): shoe[:] = True
    for k, c in P["clips"].items():
        M = m[body, c["first"]:c["first"] + c["moments"]]; v = np.einsum("nb,tbij,nj->tni", W, M[..., :3], p) + np.einsum("nb,tbi->tni", W, M[..., 3]); low = v[:, shoe, 1].min(1); say(low.min() > -.02 and low.max() < .025, "   %s: lowest point %.3f..%.3f" % (k, low.min(), low.max()))
        if not c["stride"]: continue
        sl = [0.]
        for S in (15, 19):
            u = (b0 == S) & shoe
            if not u.any(): continue
            y_ = v[:, u, 1].min(1); z = v[:, u, 2].mean(1); on = (y_ < .006) & (np.roll(y_, -1) < .006); dz = np.roll(z, -1) - z + c["stride"] / c["moments"]; on &= np.abs(dz) < .1
            # a sole that lies flat: its middle may not move against the ground
            tip = np.ptp(v[:, u, 1], axis=1); on &= (tip < tip.min() + .01)
            if on.any(): sl.append(np.abs(dz[on]).max() * c["moments"] / c["seconds"])
        say(max(sl) < .12, "   %s: a flat foot slides at most %.3f m/s" % (k, max(sl)))


R = m[..., :3]; e = np.abs(np.einsum("...ij,...kj->...ik", R, R) - np.eye(3)).max(); say(e < .01, "matrices are turns, off by %.4f" % e); say(sum(c["moments"] for c in P["clips"].values()) == P["moments"], "moments", P["moments"])
for k, c in P["clips"].items():
    q = m[:, c["first"]:c["first"] + c["moments"]]; v = np.abs(np.diff(np.concatenate([q, q[:, :1]], 1), axis=1)).max((2, 3, 4)); say(v[:, -1].max() < 1.6 * np.median(v) + .02 or v[:, -1].max() <= v[:, :-1].max(), k, "closes: last step %.3f, others up to %.3f" % (v[:, -1].max(), v[:, :-1].max()))
b = np.fromfile(d + "/" + P["files"]["crowd"], np.uint8); nc, nt = (int(x) for x in b[:8].view("<u4")); say(len(b) == 8 + nc * 16 + nt * 6, "crowd.bin", nc, "corners", nt, "triangles", len(b), "bytes"); V = b[8:8 + nc * 16].view(D); T = b[8 + nc * 16:].view("<u2").reshape(-1, 3)
for L in P["looks"]:
    print(L["name"])
    for n, (f, most) in enumerate(zip(L["forms"], (16000, 3000, 600, 120))):
        if not f: continue
        if "file" in f: q = np.fromfile(d + "/" + f["file"], np.uint8); a, z = (int(x) for x in q[:8].view("<u4")); look(q[8:8 + a * 16].view(D), q[8 + a * 16:].view("<u2").reshape(-1, 3), f"l{n}", most, L["body"])
        else: look(V[f["corner"]:f["corner"] + f["corners"]], T[f["tri"]:f["tri"] + f["tris"]], f"l{n}", most, L["body"])
print("all right" if not bad else f"{bad} things are wrong"); sys.exit(bad > 0)

"""The files of those who ride, for src/world/traffic/riderBodies.ts:  py saddled.py <folder> <name> ...
riders.json, ride/<name>.<hash>.bin (both forms: u32 corners, u32 triangles, corners as in the crowd's files, triangles with numbers of their own form), eight pictures for each, ride/moves.<hash>.bin (rows of 24 matrices, half floats, as moves.bin).
Bodies are modelled as if they were 1.72 m tall, the matrices carry their real size: nothing is to be scaled afterwards."""
import json, os, sys
import numpy as np
from acts import fall, grounded, ride, stop
from bake import skinning
from export import cloths, corners, inside, once, pictures, put, threads, tidy
from mh import WORK
from ride import line, person, seat

PARTS = ("skin", "hair", "top", "jacket", "legs", "shoes", "helmet")


def main(folder, names):
    out = folder + "/ride"; os.makedirs(out, exist_ok=True); rows, clips, looks, at = [], {}, [], 0
    for name in names:
        L = line(name); w = person(L); r, T, Q = seat(w, L); z = np.load(WORK + f"baked/{name}/baked.npz"); k = L["ride"]["size"] / 1.72; own = {}
        def lay(key, M, seconds):
            nonlocal at
            n = f"{name}_{key}"; rows.append((M * k).reshape(len(M), 72, 4)); clips[n] = dict(first=at, moments=len(M), seconds=round(float(seconds), 3)); at += len(M); own[key] = n
        lay("ride", ride(r, 32), L["ride"].get("turn", .85)); lay("stop", stop(r, 48), 6.)
        for s, key in ((1, "right"), (-1, "left")): M, ts = fall(r, s); lay(key, grounded(M, z["v1"], z["w1"])[0], ts[-1])
        C, F, forms = [], [], []; nc = nt = 0
        for f_ in (0, 1): v, f, u, n, p, W = tidy(*(z[f"{a}{f_}"] for a in "vfunpw"))[:6]; f = f[:, ::-1] if inside(v, f, n) else f; f = f if f_ else once(f, p); q = corners(v, n, u, p, W); forms.append(dict(corner=nc, corners=len(q), tri=nt, tris=len(f))); C.append(q); F.append(f.astype("<u2")); nc += len(q); nt += len(f)
        file = "ride/" + put(out, name, "bin", np.array([nc, nt], "<u4").tobytes() + np.concatenate(C).tobytes() + np.concatenate(F).tobytes()); pic = lambda i: {a: "ride/" + b for a, b in pictures(z, i, out, name + ("" if i == 0 else "_far")).items()}; helmet = next((t["colour"] for t in L.get("things", ()) if t["what"] == "hard"), None); tint = {a: [list(c) for c in L["tint"].get(a) or [[.5] * 3]][:8] for a in PARTS}
        looks.append(dict(name=name, bike=L["ride"]["bike"], size=L["ride"]["size"], saddle=round(float(r.slide / r.C["k"]), 4), cloth=cloths(L), pictures=pic(0), far=pic(1), tint=tint, clips=own, forms=[dict(file=file, **q) for q in forms])); print(name, [q["tris"] for q in forms], nc, "corners, saddle %+.0f mm" % (looks[-1]["saddle"] * 1e3), "helmet" if helmet else "no helmet", "%.0f kB" % ((os.path.getsize(folder + "/" + file) + sum(os.path.getsize(folder + "/" + x) for a in ("pictures", "far") for x in looks[-1][a].values())) / 1e3), flush=True)
    a = np.concatenate(rows).astype("<f2"); json.dump(dict(moves="ride/" + put(out, "moves", "bin", a.tobytes()), rows=len(a), cloth=threads(out, "ride/"), sides=2, clips=clips, looks=looks), open(folder + "/riders.json", "w")); print(len(a), "rows")


if __name__ == "__main__": main(sys.argv[1].rstrip("/"), sys.argv[2:])

"""Several people in the middle of their steps, on the processor:  py crowd.py <folder with moves.json> <out.png> [form] <name>[:clip:moment[:palette]] ...
One name alone: the same person at eight moments of the walk. The game's own drawing is the judge; this shows what the clothes do."""
import json, sys
import numpy as np
from looks import LOOKS, TYPES
from mh import WORK, norm
from view import Baked, show


def step(b, folder, clip, moment):
    """moves the baked corners as the game does"""
    M = json.load(open(folder + "/moves.json")); a = np.fromfile(folder + "/" + M["file"], "<f2").reshape(M["bodies"], M["moments"], 24, 3, 4).astype(float); c = M["clips"][clip]; m = a[[t["name"] for t in TYPES].index(b.look["body"]), c["first"] + moment % c["moments"]]; T = np.tensordot(b.W, m, 1); b.v = np.einsum("nij,nj->ni", T[:, :, :3], b.v) + T[:, :, 3]; b.n = norm(np.einsum("nij,nj->ni", T[:, :, :3], b.n)); return b


def one(name, folder, form, clip=None, moment=0, pick=0):
    b = Baked(name, form, {k: pick for k in ("skin", "hair", "top", "jacket", "legs", "shoes")}); b.W = np.load(WORK + f"baked/{name}/baked.npz")[f"w{form}"]; k = np.argsort(-b.W, 1)[:, :3]; w = np.take_along_axis(b.W, k, 1); w /= w.sum(1)[:, None]; b.W = np.zeros_like(b.W); np.put_along_axis(b.W, k, w, 1); clip = clip or b.look.get("clips", {}).get("walk") or ("walk_m" if next(t for t in TYPES if t["name"] == b.look["body"])["body"]["sex"] > .5 else "walk_w"); b = step(b, folder, clip, moment); s = b.look["tall"]; s = (s[0] + s[1]) / 2 / 1.72; b.v *= s; return b


if __name__ == "__main__":
    folder, out = sys.argv[1:3]; a = sys.argv[3:]; form = int(a.pop(0)) if a[0].isdigit() else 0
    if len(a) == 1:
        n = a[0].split(":"); P = [(one(n[0], folder, form, n[1] if len(n) > 1 else None, i * 4), ((i - 3.5) * .95, 0), 62) for i in range(8)]; show(out, P, (0, 1.25, 11.5), (0, .86, 0), 9.5, (1900, 520), ss=2)
    else:
        P = []; rg = np.random.default_rng(4)
        for i, q in enumerate(a): q = q.split(":"); P.append((one(q[0], folder, form, q[1] if len(q) > 1 and q[1] else None, int(q[2]) if len(q) > 2 else int(rg.integers(32)), int(q[3]) if len(q) > 3 else 0), ((i - (len(a) - 1) / 2) * .85, -1.2 * (i % 2)), 180 * (i % 3 == 2) + rg.uniform(-18, 18)))
        show(out, P, (.6, 1.6, .75 * len(a) + 2.5), (0, .92, 0), 30, (1900, 800), ss=2)

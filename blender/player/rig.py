"""Bones of a person: rig.py <person> -> WORK/<person>_rig.npz: names, parent, joint (n,3) and end (n,3) in metres in the pose of the base mesh (arms 18 degrees from the body), body weights W (corners of level v1, n).
   The weights come from Blender's heat method (rig_heat.py), twist bones and a little smoothing are added here."""
import sys, os, subprocess
import numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import WORK
from skin_body import fingers, joint

# name: parent, joint. Left side only (x > 0 is her left: she looks to -y)
HALF = dict(clav=("chest", (.018, -.015, 1.362)), uarm=("clav", (.163, .010, 1.332)), farm=("uarm", (.236, .027, 1.068)), hand=("farm", (.337, -.024, .870)),
            thigh=("hips", (.088, .012, .858)), shin=("thigh", (.107, .000, .462)), foot=("shin", (.124, .040, .078)), toe=("foot", (.142, -.078, .024)))
MID = dict(hips=(None, (0, .012, .905)), spine1=("hips", (0, .010, .985)), spine2=("spine1", (0, .018, 1.085)), chest=("spine2", (0, .022, 1.190)), neck=("chest", (0, .010, 1.385)), head=("neck", (0, -.012, 1.468)))


def bones(B):
    J = {k: (p, np.array(q, float)) for k, (p, q) in MID.items()}
    for s, k in (("L", 1), ("R", -1)):
        for n, (p, q) in HALF.items(): J[n + s] = (p if p in MID else p + s, np.array(q) * [k, 1, 1])
        for n, q in zip(("thumb", "index", "middle", "ring", "pinky"), fingers(B)):
            a, b = joint(q, q["joints"][2 if n != "thumb" else 1]), joint(q, q["joints"][1 if n != "thumb" else 0]); m = np.array([-k, 1, 1])
            if n == "thumb": a = a + (a - b) * .25
            J[n + "1" + s] = ("hand" + s, a * m); J[n + "2" + s] = (n + "1" + s, b * m); J["_" + n + s] = (n + "2" + s, q["tip"] * m)
    return J


if __name__ == "__main__":
    name = sys.argv[1]; B = dict(np.load(f"{WORK}/body.npz")); J = bones(B); names = [k for k in J if k[0] != "_"]; par = [names.index(J[k][0]) if J[k][0] else -1 for k in names]; P = np.array([J[k][1] for k in names]); E = np.zeros_like(P)
    ends = dict(head=(0, -.02, 1.64), chest=tuple(J["neck"][1]), hips=tuple(J["spine1"][1]))
    for i, k in enumerate(names):
        c = [j for j, p in enumerate(par) if p == i and names[j].rstrip("LR") in ("spine1", "spine2", "chest", "neck", "head", "uarm", "farm", "hand", "shin", "foot", "toe", "middle1") or p == i and names[j][:-1].endswith("2")]
        E[i] = ends[k] if k in ends else P[c[0]] if c else J["_" + k[:-2] + k[-1]][1] if "2" in k else P[i] + [0, -.055, 0]
    np.savez(f"{WORK}/{name}_rig0.npz", names=names, parent=par, joint=P, end=E, v=B["v1"], f=B["f1"]); here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([f"{WORK}/run.sh", f"{here}/rig_heat.py", "--", f"{WORK}/{name}_rig0.npz", f"{WORK}/{name}_heat.npy"]); W = np.load(f"{WORK}/{name}_heat.npy").astype(np.float64); v, f = B["v1"], B["f1"]; print("unbound corners", (W.sum(1) < .5).sum())
    W /= np.maximum(W.sum(1), 1e-9)[:, None]; n = len(v); e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 3]], f[:, [3, 0]]]); A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr(); A = ((A + A.T) > 0).astype(float); A = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    for _ in range(12): W = .5 * W + .5 * (A @ W)
    # twist: half of the upper arm next to the shoulder and half of the forearm next to the wrist follow bones of their own
    add = []
    for s in "LR":
        for a, b, t in (("uarm", "farm", "utw"), ("farm", "hand", "ftw")):
            i, j = names.index(a + s), names.index(b + s); d = P[j] - P[i]; q = ((v - P[i]) @ d) / (d @ d); k = np.clip((q - .15) / .7, 0, 1); k = k * k * (3 - 2 * k)
            if t == "utw": k = 1 - k                                           # the part at the shoulder does not turn with the arm
            w = W[:, i].copy(); add.append((t + s, i, P[i] + d * (.0 if t == "utw" else .5), P[j], w * k)); W[:, i] = w * (1 - k)
    for t, i, a, b, w in add: names.append(t); par.append(i); P = np.vstack([P, a]); E = np.vstack([E, b]); W = np.hstack([W, w[:, None]])
    np.savez(f"{WORK}/{name}_rig.npz", names=names, parent=par, joint=P, end=E, W=W.astype(np.float32)); print(len(names), "bones"); [print(k, names[par[i]] if par[i] >= 0 else "-", P[i].round(3), E[i].round(3)) for i, k in enumerate(names)]

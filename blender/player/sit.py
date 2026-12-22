"""Clothes in a pose of the engine's (a person seated at a café table): sit.py <person> [level] -> WORK/<person>_sit.npz

The pose comes from engine/export/people_cafe.py (WORK/<person>_sit_pose.npz): the bones as her figure in girl.bin's frame has them, in steps from
standing to the pose, and what she touches there (seat, back of the chair, table, cup) as points with their outward normals. The garments that
clothes.py hung on her standing (level 1 by default) move with the body from standing into the pose, jeans first, then the shirt over them, then the
jacket over both, and settle there under gravity on the table and against the chair's back (the seat is left out: people_cafe.py lays what went into it onto it):
the folds of sitting come from the cloth, not from the skinning.

Out: for each garment its corners as they hung standing and as they lie in the pose (this frame: z up, metres), triangles, and normals."""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import PEOPLE, WORK
from cloth import Garment, Body, run, norm
from clothes import Wearer
from shoes import SOLE

A = np.array([[-1.0, 0, 0], [0, 0, 1], [0, -1, 0]])            # this frame -> girl.bin's (export.py: x -> -x, z up -> y up, y -> -z)
STIFF = dict(jeans=dict(band=6), tee={}, jacket=dict(W=4, CL=4, CR=4, K=3))
KIND = dict(jeans=dict(weight=.4, thick=.0015, B=1.2e-4), tee=dict(weight=.17, thick=.0018, B=1.2e-5), jacket=dict(weight=.38, thick=.0026, mu=.3, B=7e-5 * float(os.environ.get("SIT_JBEND", 3))))
GIVE = dict(jeans=22, tee=22, jacket=float(os.environ.get("SIT_JGIVE", 0)))   # how far a fold may set: a drill jacket that took every crease looked like crushed paper
MOVE, SETTLE = 170, int(os.environ.get("SIT_SETTLE", 0))                                         # steps from standing into the pose, and to settle in it
PIN = os.environ.get("SIT_PIN", "follow")                       # the waistband follows her waist, lower by DROP at the back and front alike
DROP = float(os.environ.get("SIT_DROP", .015))
TOUCH = os.environ.get("SIT_TOUCH", "1") == "1"
RIDE = os.environ.get("SIT_RIDE", "1") == "1"
GROW = (40, .03)               # what she touches grows into place over these steps, from this far inside: cloth that hung where it now stands is
                               # pushed out by it slowly, instead of jumping out of it at once


def load(name, what, level):
    """a garment as clothes.py saved it, ready to run again"""
    D = np.load(f"{WORK}/{name}_{what}_{level}.npz")
    g = Garment.__new__(Garment)
    g.uv, g.f, g.pan, g.names = D["uv"].astype(float), D["f"].astype(np.int64), D["pan"], [str(k) for k in D["names"]]
    g.x = D["x"].astype(float); g.v = np.zeros_like(g.x); g.h = float(D["h"]); g.sew = D["sew"].astype(np.int64); g.one = D["one"].astype(np.int64)
    g.edge = {}
    for k in D.files:
        if k.startswith("e_"):
            p, e = k[2:].split("_", 1)
            g.edge[p, e] = D[k]
    st = STIFF[what]
    g.stiff = np.array([st.get(g.names[k], 1.) for k in g.pan]); g.folded = True; g.mem = None
    g.springs()
    return g


def main():
    name = sys.argv[1]; level = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    P = dict(np.load(f"{WORK}/{name}_sit_pose.npz"))             # all of it now: the exporter may write the next pose while this runs
    k = PEOPLE[name]["stature"]; o = np.array([0, SOLE, 0])
    w = Wearer(name); rig = w.rig
    order = [list(P["names"]).index(n) for n in rig.names]
    Me = P["M"][:, order]                                        # (frames, bones, 3, 4), girl.bin's frame
    R = np.einsum("ji,fbjk,kl->fbil", A, Me[..., :3], A)
    t = np.einsum("ji,fbj->fbi", A, np.einsum("fbij,j->fbi", Me[..., :3], o) + Me[..., 3] / k - o)
    Mb = np.concatenate([R, t[..., None]], -1)
    use = P["touch_k"] != 0 if "touch_k" in P else np.ones(len(P["touch_p"]), bool)   # not the seat: people_cafe.py lays what went into it onto it
    extra = ((P["touch_p"][use] / k - o) @ A, P["touch_n"][use] @ A)   # A orthonormal: A^T x = x @ A
    print(f"{name}: {len(Mb)} poses, {len(extra[0])} points she touches", flush=True)

    def pose(s):
        u = min(1.0, s / MOVE); u = u * u * (3 - 2 * u); f = u * (len(Mb) - 1); i = min(int(f), len(Mb) - 2); a = f - i
        return Mb[i] * (1 - a) + Mb[i + 1] * a

    def skin(M):
        return rig.skin(w.v, w.W, M, w.n)

    done = {}
    t0 = time.time()
    rest_p, _ = skin(Mb[0]); now = {"p": rest_p}
    only = os.environ.get("SIT_ONLY", "jeans,tee,jacket").split(",")
    for what in only:
        g = load(name, what, level); kk = dict(KIND[what]); B = kk.pop("B")
        rest = g.x.copy()
        under = [done[q] for q in done]                         # the garments under this one, as they went (one place per step)
        act = np.flatnonzero(g.used & (g.one == np.arange(len(g.one))))
        went = []

        def body(s, touch):
            p, n = skin(pose(s)); now["p"] = p
            more = [(u["went"][min(s, len(u["went"]) - 1)], u["wn"][min(s, len(u["wn"]) - 1)]) for u in under]
            if touch is not None:
                g_ = max(0.0, 1 - touch / GROW[0]) * GROW[1]
                more.append((extra[0] - extra[1] * g_, extra[1]))
            for q, m in more: p, n = np.vstack([p, q]), np.vstack([n, m])
            return Body(p, n)

        # each corner rides on the skin nearest to it as she stood (its bones' blend): a sleeve goes up with the arm and the solver is left only
        # what gravity and the body's pushing do to it, instead of dragging the whole jacket after an arm that slid out of it
        from scipy.spatial import cKDTree
        _, nb = cKDTree(rest_p).query(g.x[act])
        Wc = w.W[nb]
        last = {"T": np.tensordot(Wc, pose(0), 1)}

        def keep(x, s):
            if RIDE:
                T = np.tensordot(Wc, pose(s), 1); T0 = last["T"]; last["T"] = T
                x = np.einsum("nij,nj->ni", T[:, :, :3], np.einsum("nij,nj->ni", np.linalg.inv(T0[:, :, :3]), x - T0[:, :, 3])) + T[:, :, 3]
            full = np.zeros_like(g.x); full[act] = x; full = full[g.one]
            a, b, c = (full[g.f[:, j]] for j in range(3)); fn = np.cross(b - a, c - a); nn = np.zeros_like(full)
            for j in range(3): np.add.at(nn, g.one[g.f[:, j]], fn)
            went.append((full.astype(np.float32), norm(nn[g.one]).astype(np.float32)))
            return x
        pin = None
        if what == "jeans" and PIN != "none":                  # the waistband: held where it sits on her, or (PIN=fixed) at its standing height
            top = np.unique(g.one[g.edge["band", "top"]])
            if PIN == "fixed":
                pin = (top, 1.006)
            else:
                from scipy.spatial import cKDTree
                trunk = np.flatnonzero(w.W[:, [rig.names.index(b) for b in ("hips", "spine1", "spine2")]].sum(1) > .5)   # not a hand that hangs by her side
                _, at = cKDTree(rest_p[trunk]).query(g.x[top]); at = trunk[at]; dz = g.x[top, 2] - rest_p[at, 2]
                pin = (top, lambda s: now["p"][at, 2] + dz - DROP * min(1.0, s / MOVE))
        sub = 25 if level == 0 else 55                         # finer cloth needs more rounds to hold its lengths (clothes.py `finest`)
        run(g, lambda s: body(s, None), MOVE, B, say=f"{what} sits", sub=sub, give=GIVE[what], rate=.10, pin=pin, carry=keep, **kk)
        if SETTLE: run(g, lambda s: body(MOVE + s, s if TOUCH else None), SETTLE, B, say=f"{what} settles", sub=sub, give=30, pin=pin, damp=.88, **kk)
        x = g.x.copy(); n = g.normals()
        done[what] = dict(went=[q for q, _ in went] + [x.astype(np.float32)], wn=[m for _, m in went] + [n.astype(np.float32)], rest=rest, x=x, n=n, f=g.f)
        print(f"{what}: {len(x)} corners, {time.time() - t0:.0f} s", flush=True)
    out = {}
    for what, d in done.items():
        out.update({f"{what}_rest": d["rest"], f"{what}_x": d["x"], f"{what}_n": d["n"], f"{what}_f": d["f"]})
    np.savez(f"{WORK}/{name}_sit{os.environ.get('SIT_OUT', '')}.npz", key=P["key"], **out)
    print("done", flush=True)


if __name__ == "__main__":
    main()

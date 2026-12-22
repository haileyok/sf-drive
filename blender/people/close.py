"""People of the crowd for the near view (engine part `people`): a look of looks.py dressed as for the pavement, put into a pose of its own (weight
on one leg, a hand in a pocket, a phone, a cup, leaning on a wall), its clothes simulated on the way into that pose so that they fold where they
pull, and baked once more with many more triangles and a larger picture. Their resting pose is that pose: the engine shows them as baked.

    py close.py stand <name> <pose>     dressed, the simulation remembered     WORK/stand/<name>_c.pkl
    py close.py pose <name> <pose>      into the pose, the clothes simulated   WORK/made/<name>_c.pkl
    py close.py bake <name> <pose>      forms and pictures                     WORK/baked/<name>_c/
    py close.py look <name> <pose>      a quick picture of the bones' pose      WORK/look/close_<name>.png

Everything in the page's axes: x to their right, y up, z where they look, metres, soles on y = 0. A pose is a dictionary (POSES): which leg
carries, how the hips and the back turn, where each hand goes and how it holds."""
import copy, os, pickle, sys, time
import numpy as np
import bake, make, ride
from mh import BI, BONES, FING, PARENT, WORK, norm, normals, turn, between
from looks import LOOKS
from saddle import NAMES, go

X, Y, Z = np.eye(3)
PAR = dict(PARENT) | {f"finger{q}-{b}.{S}": ("hand" + S if b == 1 else f"finger{q}-{b - 1}.{S}") for S in "LR" for q in range(1, 6) for b in range(1, 4)}
SIDE = dict(L=-1, R=1)                                                       # the left side is at -x

# poses: weight: the leg that carries; shift: hips over it (m); drop: the free side of the pelvis lower (degrees); turn: hips about y;
# back: (forward, to the side, twist) in degrees spread over spine and chest; head: (down, turn, tilt); free: the other foot (sideways, ahead, out
# in degrees); arms: side -> (what, details); grip: side -> how much the fingers close (0 as they hang, 1 round a cup)
POSES = dict(
    rest=dict(weight="R", shift=.03, drop=3, turn=0, back=(2, -2, 0), head=(4, 0, 2), free=(.02, .06, 14), arms=dict(L=("hang", {}), R=("hang", {}))),
    pocket=dict(weight="L", shift=.035, drop=4, turn=-4, back=(1, 3, 4), head=(6, -12, -3), free=(.05, .10, 18),
                arms=dict(L=("pocket", dict(deep=.06)), R=("pocket", dict(deep=.05)))),
    phone=dict(weight="R", shift=.03, drop=3, turn=5, back=(8, -2, 0), head=(28, 4, 0), free=(.03, .08, 12),
               arms=dict(L=("hang", dict(out=4)), R=("phone", dict(at=(.05, -.05, .30)))), grip=dict(R=.35)),
    phone2=dict(weight="L", shift=.03, drop=3, turn=-3, back=(10, 2, 0), head=(32, -3, 2), free=(.04, .05, 10),
                arms=dict(L=("phone", dict(at=(-.035, -.06, .29), both=True)), R=("phone", dict(at=(.035, -.07, .28), both=True))), grip=dict(L=.3, R=.3)),
    cup=dict(weight="L", shift=.032, drop=3, turn=-6, back=(1, 2, 3), head=(2, 18, 0), free=(.06, .09, 20),
             arms=dict(L=("cup", dict(at=(-.13, -.17, .25))), R=("pocket", dict(deep=.05))), grip=dict(L=.6)),
    talk=dict(weight="R", shift=.028, drop=3, turn=0, back=(0, -2, 6), head=(0, 0, 4), free=(.03, .10, 16),
              arms=dict(L=("cross", {}), R=("gesture", dict(at=(.17, -.06, .30)))), grip=dict(L=.35, R=.2)),
    listen=dict(weight="L", shift=.03, drop=4, turn=0, back=(0, 3, -4), head=(-2, 0, -5), free=(.05, .07, 16),
                arms=dict(L=("pocket", dict(deep=.06)), R=("hang", dict(out=3)))),
    light=dict(weight="R", shift=.03, drop=3, turn=0, back=(-1, -1, 0), head=(-14, 10, 0), free=(.03, .05, 12),
               arms=dict(L=("hang", {}), R=("cup", dict(at=(.12, -.19, .24)))), grip=dict(R=.6)),
    signal=dict(weight="L", shift=.03, drop=3, turn=3, back=(-1, 1, 0), head=(-11, -16, 1), free=(.04, .07, 14),
                arms=dict(L=("pocket", dict(deep=.055)), R=("hang", dict(out=2)))),
    lean=dict(weight="L", shift=.02, drop=2, turn=0, back=(-4, 1, 0), head=(2, 8, 2), free=(.10, .20, 22), lean=6,           # hands in the pockets: crossed arms
              arms=dict(L=("pocket", dict(deep=.06)), R=("pocket", dict(deep=.045)))),                                          # tore the jacket off in the cloth run
)


def ik(a, t, l1, l2, pole):
    """two bones from a towards t: the joint between them, bent towards pole"""
    d = t - a; L = np.linalg.norm(d); L = np.clip(L, abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4); u = norm(d); t = a + u * L
    x = (l1 * l1 - l2 * l2 + L * L) / (2 * L); h = np.sqrt(max(l1 * l1 - x * x, 0)); p = norm(pole - u * (pole @ u)); return a + u * x + p * h, t


def aim(d0, p0, d1, p1):
    """the turn that takes direction d0 to d1 and, round it, p0 to p1"""
    def fr(d, p): d = norm(d); p = norm(p - d * (p @ d)); return np.stack([d, p, np.cross(d, p)], 1)
    return fr(d1, p1) @ fr(d0, p0).T


class Stand:
    """the bones of a person (mh.Person, the crowd's resting pose) in a pose of POSES: T world turns and Q places of every bone"""
    def __init__(s, P, pose):
        s.P, s.J, s.k = P, P.J, dict(pose)
        s.T, s.Q = s.solve()

    def fk(s, local, world):
        T, Q = {}, {}
        for n in NAMES:
            p = PAR.get(n)
            if p is None: T[n] = world.get(n, local.get(n, np.eye(3))); Q[n] = s.J[n] + s.k.get("_move", np.zeros(3)); continue
            T[n] = world.get(n, T[p] @ local.get(n, np.eye(3))); Q[n] = Q[p] + T[p] @ (s.J[n] - s.J[p])
        return T, Q

    def solve(s):
        k, J = s.k, s.J; c = SIDE[k["weight"]]; free = "L" if k["weight"] == "R" else "R"
        # the hips: over the leg that carries, the other side lower, turned; lower a little, as the free knee bends
        R_h = turn(Y, k.get("turn", 0)) @ turn(Z, -c * k.get("drop", 0)) @ turn(X, -k.get("lean", 0) * .4)
        move = np.array([c * k.get("shift", 0), -.006, -.015 * k.get("lean", 0) / 6])
        loc = {"hips": R_h}
        bf, bs, bt = k.get("back", (0, 0, 0))
        for b, w in (("spine", .45), ("chest", .55)): loc[b] = turn(Y, bt * w) @ turn(Z, c * (bs + k.get("drop", 0) * 1.1) * w) @ turn(X, (bf + k.get("lean", 0)) * w)
        hf, ht, hr = k.get("head", (0, 0, 0))
        loc["neck"] = turn(Y, ht * .4) @ turn(X, hf * .45) @ turn(Z, hr * .4); loc["head"] = turn(Y, ht * .6) @ turn(X, hf * .55) @ turn(Z, hr * .6)
        # shoulders not level: the side over the carrying leg lower
        for S in "LR": loc["clav" + S] = turn(Z, SIDE[S] * (-2.5 if S == k["weight"] else 1.5))
        s.k["_move"] = move
        T, Q = s.fk(loc, {})
        # legs: the carrying foot where it stood, the other one aside and ahead and turned out; knees forward
        world = {}
        for S in "LR":
            a = Q["thigh" + S]; foot = J["foot" + S].copy(); yaw = 6
            if S == free: fx, fz, yaw = k.get("free", (0, 0, 10)); foot = foot + [SIDE[S] * fx, 0, fz]; foot[1] += .004
            l1, l2 = np.linalg.norm(J["shin" + S] - J["thigh" + S]), np.linalg.norm(J["foot" + S] - J["shin" + S])
            knee, t = ik(a, foot, l1, l2, np.array([SIDE[S] * .12, 0, 1.]))
            pole0 = np.array([0, 0, 1.])
            world["thigh" + S] = aim(J["shin" + S] - J["thigh" + S], pole0, knee - a, np.array([SIDE[S] * .12, 0, 1.]))
            world["shin" + S] = aim(J["foot" + S] - J["shin" + S], pole0, t - knee, np.array([SIDE[S] * .12, 0, 1.]))
            world["foot" + S] = world["toe" + S] = turn(Y, -SIDE[S] * (yaw - 6))
        T, Q = s.fk(loc, world)
        # arms: each hand to its place, the elbow out and back, the hand turned as it holds
        for S in "LR":
            what, d = k["arms"][S]; o = SIDE[S]
            if what == "hang":
                loc["uarm" + S] = turn(Z, o * d.get("out", 0)) @ turn(X, d.get("swing", 0)); continue
            sh = Q["uarm" + S]; l1, l2 = np.linalg.norm(J["farm" + S] - J["uarm" + S]), np.linalg.norm(J["hand" + S] - J["farm" + S])
            chest = Q["chest"]; Rc = T["chest"]
            if what == "pocket":                                                     # the hand in the front pocket of the trousers, the wrist at its opening
                hip = Q["thigh" + S]; tgt = hip + T["hips"] @ np.array([o * .07, -.02 - d.get("deep", .05), .07]); pole = np.array([o * .7, -.1, -.7]); palm, fing = np.array([-o * .8, 0, .2]), np.array([0, -1, .25])
            elif what == "phone":
                x, y, z = d["at"]; tgt = chest + Rc @ np.array([o * abs(x) if not d.get("both") else x, y, z]); pole = np.array([o * .5, -.8, -.2]); palm, fing = Rc @ np.array([-o * .5, .75, .3]), Rc @ np.array([-o * .55, .35, .75])
            elif what == "cup":
                x, y, z = d["at"]; tgt = chest + Rc @ np.array([x, y, z]); pole = np.array([o * .5, -.9, -.2]); palm, fing = Rc @ np.array([-o * 1, .1, 0]), Rc @ np.array([0, .1, 1])
            elif what == "gesture":
                x, y, z = d["at"]; tgt = chest + Rc @ np.array([o * abs(x), y, z]); pole = np.array([o * .6, -.8, -.1]); palm, fing = Rc @ np.array([-o * .2, .8, .5]), Rc @ np.array([o * .3, .2, 1])
            elif what == "cross":                                                    # arms folded: the hand on the other upper arm, one forearm over the other
                other = "R" if S == "L" else "L"; tgt = chest + Rc @ np.array([-o * .14, .04 - (.03 if S == "L" else 0), .15 + (.025 if S == "L" else 0)]); pole = np.array([o * .8, -.5, .1]); palm, fing = Rc @ np.array([0, 0, -1.]), Rc @ np.array([-o * 1, .15, 0])
            elbow, t = ik(sh, tgt, l1, l2, pole)
            world["uarm" + S] = aim(J["farm" + S] - J["uarm" + S], J["hand" + S] - J["farm" + S], elbow - sh, t - elbow)     # the elbow bends in the plane of both
            fa = t - elbow
            world["farm" + S] = aim(J["hand" + S] - J["farm" + S], s.palm(S), fa, palm)
            world["hand" + S] = aim(J[f"finger3-1.{S}"] - J["hand" + S], s.palm(S), fing, palm)
        T, Q = s.fk(loc, world)
        # fingers: closed round what the hand holds
        g = k.get("grip", {})
        for S in "LR":
            if not g.get(S): continue
            n = s.palm(S)
            for q in range(1, 6):
                for b in range(1, 4):
                    nm = f"finger{q}-{b}.{S}"; dv = J[f"finger{q}-{b + 1}.{S}"] - J[nm]; ax = norm(np.cross(dv, n)); a = g[S] * ((25, 20, 15)[b - 1] if q == 1 else (35, 55, 40)[b - 1])
                    loc[nm] = turn(ax, a)
        return s.fk(loc, world)

    def palm(s, S):
        """which way the palm looks as the hand hangs: across the thumb and the little finger, to the side the fingers curl"""
        J = s.J; h = J["hand" + S]; n = norm(np.cross(J[f"finger2-1.{S}"] - h, J[f"finger5-1.{S}"] - h)); tip = J[f"finger3-4.{S}"] - J[f"finger3-1.{S}"]
        return n if n @ tip > 0 else -n

    def matrices(s): return np.stack([np.c_[s.T[n], s.Q[n] - s.T[n] @ s.J[n]] for n in NAMES])


# who of the crowd stands near the first view and the café, in which pose, and what they hold instead of what their look gives them
# (a thing on the side of the hand that holds it in the pose; nothing in a hand that is folded or in a pocket)
CAST = dict(
    m24=("phone", None), w28=("cup", ("cup:L",)), m30=("signal", ("cap",)), w09=("rest", ("crossbody",)), m05=("pocket", ()),
    w13=("talk", ("crossbody",)), w29=("listen", ()), m12=("lean", ()), w04=("rest", ()), m16=("cup", ("beanie", "cup:L")),
    m22=("pocket", ("backpack",)), w05=("talk", ("crossbody",)), m14=("listen", ("phone",)), w16=("phone2", ("phone",)), m21=("lean", ()),
    w20=("cup", ("cup:L", "crossbody")), w03=("rest", ()),
)


def line(name): return next(l for l in LOOKS if l["name"] == name)


def close_line(name):
    """the look, named apart so that nothing of the game's crowd is overwritten"""
    L = dict(line(name)); L["name"] = name + "_c"
    hold = CAST.get(name, (None, None))[1]
    if hold is not None:
        was = {t["what"]: t for t in L.get("things", ())}; L["things"] = tuple(dict(was.get(h.split(":")[0], {}), what=h.split(":")[0], **({"side": h.split(":")[1]} if ":" in h else {})) for h in hold)
    if not any(l["name"] == L["name"] for l in LOOKS): LOOKS.append(L)
    return L


def stand(name, pose=None):
    L = close_line(name); plain = make.finished
    def finished(w, q, g): sim = (len(q["x"]), q["f"].copy()); q = plain(w, q, g); q["sim"], q["fit"] = sim, g["fit"]; q["free"] = g.get("free", False); return q
    make.finished = finished
    try: d = make.make(L)
    finally: make.finished = plain
    d["look"] = L; P = bake.unsilled([p for p in d["pieces"] if len(p["f"])]); J = d["J"]
    for i in reversed(range(len(P))):
        q = P[i]; ov = bake.worn_over(P, i)
        if ov: q["x"] = bake.tuck(q["x"], ov, .0022, free=bake.bare(q["W"]) if q["part"] == 0 else None, arm=bake.limb(q["W"])); q["n"] = normals(q["x"], q["f"]); [q.pop(k, None) for k in ("_kd", "_kt", "_out")]
    bake.rolled(P, J); bake.calm(P, J); bake.settled(P, J); bake.outside(P, J); bake.hidden(P); d["pieces"] = P; [p.pop(k, None) for p in P for k in ("_kd", "_kt", "_out", "cap")]
    os.makedirs(WORK + "stand", exist_ok=True); pickle.dump(d, open(WORK + f"stand/{L['name']}.pkl", "wb")); os.remove(WORK + f"made/{L['name']}.pkl"); return d


def posed(name, pose):
    """into the pose: the body by its bones (fingers too), every garment by the simulation (ride.cloth), the rest with the bones"""
    t0 = time.time(); L = close_line(name); d = pickle.load(open(WORK + f"stand/{L['name']}.pkl", "rb")); P = d["pieces"]; w = ride.person(L); J = w.P.J
    st = Stand(w.P, POSES[pose]); full = st.matrices(); M = full[:24]; V = go(full, w.P.W, w.P.v); Jr = {b: st.Q[b] for b in BONES}
    P2 = copy.copy(w.P); P2.v0, P2.v, P2.J0, P2.J = w.P.v, V, dict(J), Jr; w2 = copy.copy(w); w2.P = P2
    inner, done = [], []; T_ = d["wearer"]["J"]["neck"][1]
    for p in P:
        if p["part"] == 5 and p["kind"] not in ("straps", "plain"): x = go(M, p["W"], p["x"]); inner.append(dict(x=x, n=normals(x, p["f"]), x0=p["x"], n0=p["n"], x1=x, n1=normals(x, p["f"]))); p["to"] = x
        elif p["kind"] == "skin": p["to"] = go(full, w.P.W, p["x"]) if len(p["x"]) == len(w.P.W) else go(M, p["W"], p["x"])
        elif "sim" in p:
            n, f = p["sim"]; X0 = p["x"][:n].copy(); X1 = ride.cloth(w2, p, inner, M, d["wearer"]["J"], T_); n0, n1 = normals(X0, f), normals(X1, f); inner.append(dict(x=X1, n=n1, x0=X0, n0=n0, x1=X1, n1=n1)); done.append((p, X0, X1, f)); y = np.empty_like(p["x"]); y[:n] = X1
            if len(y) > n: y[n:] = ride.Bound(p["x"][n:], p["W"][n:], X0, f, p["W"][:n]).to(M, X1)
            p["to"] = y
            if len(y) > n:
                o = dict(p, x=y, n=normals(y, p["f"])); i = np.flatnonzero((p["A"][:, 2] == 8) & (y[:, 1] > Jr["neck"][1] - .08) & (np.linalg.norm(y - Jr["neck"], axis=1) < .16))
                if len(i) > 20: bake.behind(o, i, .002); p["to"] = o["x"]
    for p in P:
        if "to" in p: continue
        own = [q for q in done if q[0]["part"] == p["part"]]
        if own and p["kind"] in ("lining", "sill", "plain"): q, X0, X1, f = own[-1]; p["to"] = ride.Bound(p["x"], p["W"], X0, f, q["W"][:len(X0)]).to(M, X1)
        elif p["kind"] == "straps" and p["part"] == 6: p["to"] = ride.laid(p, done, M)
        else: p["to"] = go(M, p["W"], p["x"])
    for p in P: p["x"] = p.pop("to"); p["n"] = normals(p["x"], p["f"]); [p.pop(k, None) for k in ("x0", "n0", "x1", "n1", "_kd", "_kt", "_out")]; p.pop("sim", None); p.pop("fit", None)
    for p in P:
        if p["part"] in (2, 3, 4) and p["kind"] != "plain": ride.under(p, [q for q in P if q["part"] == 6], M)
    low = min(p["x"][:, 1].min() for p in P if p["part"] == 5) if any(p["part"] == 5 for p in P) else 0.
    d["pieces"], d["J"] = P, Jr | {"_top": st.Q["head"] + st.T["head"] @ (J["_top"] - J["head"])}; d["rest"] = (st.T, st.Q); d["pose"] = pose
    os.makedirs(WORK + "posed", exist_ok=True); pickle.dump(d, open(WORK + f"posed/{L['name']}.pkl", "wb")); pickle.dump(d, open(WORK + f"made/{L['name']}.pkl", "wb"))
    print("  ", L["name"], pose, "posed after %.0f s, soles at %+.1f mm" % (time.time() - t0, low * 1e3), flush=True)


def crotch(d, d0):
    """the seat of the trousers where the simulation let a fold hang between the legs: the cloth there smoothed out like a drum skin (the fold
    goes up into the cloth round it), then kept 2 mm off the skin"""
    from scipy.spatial import cKDTree
    T, Q = d["rest"]; c = (Q["thighL"] + Q["thighR"]) / 2; out = []
    s1 = d["pieces"][0]; n1 = normals(s1["x"], s1["f"]); kd = cKDTree(s1["x"])
    for p, p0 in zip(d["pieces"], d0["pieces"]):
        if p["part"] != 4 or p["kind"] in ("plain", "sill", "lining") or len(p["x"]) != len(p0["x"]): continue
        x = p["x"].copy(); dx = np.abs(x[:, 0] - c[0]); dy = x[:, 1] - c[1]; dz = np.abs(x[:, 2] - c[2])
        w = forms_smooth(.085, .045, dx) * forms_smooth(-.38, -.27, dy) * forms_smooth(.02, -.04, dy) * forms_smooth(.16, .10, dz)
        if w.max() <= 0: continue
        e = np.unique(np.sort(np.vstack([p["f"][:, [0, 1]], p["f"][:, [1, 2]], p["f"][:, [2, 0]]]), 1), axis=0); x0 = x.copy()
        for k in range(140):
            acc = np.zeros_like(x); cnt = np.zeros(len(x))
            np.add.at(acc, e[:, 0], x[e[:, 1]]); np.add.at(acc, e[:, 1], x[e[:, 0]]); np.add.at(cnt, e[:, 0], 1); np.add.at(cnt, e[:, 1], 1)
            x += (acc / np.maximum(cnt, 1)[:, None] - x) * (.6 * w)[:, None]
            if k % 10 == 9:                                                   # never into the body
                i = kd.query(x, workers=8)[1]; g = ((x - s1["x"][i]) * n1[i]).sum(1); x += n1[i] * np.maximum(.002 - g, 0)[:, None] * (w > 0)[:, None]
        p["x"] = x; p["n"] = normals(x, p["f"]); out.append(f"{p['kind']}: {int((w > .5).sum())} corners smoothed, moved by {np.linalg.norm(x - x0, axis=1).max() * 1e3:.0f} mm at most")
    return out


def forms_smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def headless(name):
    """the posed person without the crowd's head (heads.py fits ICT's in its place): its skin above ICT's neck and its eyes go"""
    import heads
    L = close_line(name); f = WORK + f"near/{name}_fit.npz"
    if not os.path.exists(f): heads.fit(name)
    src = WORK + f"posed/{L['name']}.pkl"; d = pickle.load(open(src if os.path.exists(src) else WORK + f"made/{L['name']}.pkl", "rb")); gone = np.load(f)["gone"]; P = d["pieces"]
    if len(P[0]["f"]) == len(gone):
        if not os.path.exists(src): os.makedirs(WORK + "posed", exist_ok=True); pickle.dump(d, open(src, "wb"))
        d0 = pickle.load(open(WORK + f"stand/{L['name']}.pkl", "rb")); fixed = crotch(d, d0); fixed and print("   ", L["name"], "trousers between the legs:", "; ".join(fixed), flush=True)
        P[0]["f"] = P[0]["f"][~gone]; d["pieces"] = [p for p in P if p["kind"] not in ("eye", "beard", "brows", "lashes")]; d["headless"] = True
        br = float(np.load(f).get("bridge", 0.0)) if "bridge" in np.load(f).files else 0.0; Th = d["rest"][0]["head"]
        for p in d["pieces"]:
            if p["kind"] in ("frame", "lens"): p["x"] = p["x"] + Th @ np.array([0, 0, br])         # glasses onto ICT's nose
        pickle.dump(d, open(WORK + f"made/{L['name']}.pkl", "wb")); print("  ", L["name"], "without the crowd's head: %d triangles of its skin went, and the eyes" % gone.sum(), flush=True)


def baked(name, pose=None):
    """the forms and pictures of bake.py, the closest with about four times the triangles and four times the picture, without the crowd's head"""
    headless(name)
    L = close_line(name); I = np.tile(np.c_[np.eye(3), np.zeros(3)], (24, 1, 1)); bake.poses = lambda J: [I]; nothing = lambda *a: None
    bake.rolled = bake.calm = bake.settled = bake.outside = bake.hidden = nothing; bake.cage = lambda P, J: []; bake.cells = lambda C, A, pic, size: A          # no cage: the engine makes the far forms itself
    bake.BUD0 = {k: int(v * 5.5) for k, v in bake.BUD0.items()}; bake.PART0 = {k: int(v * 5.5) for k, v in bake.PART0.items()}; bake.MOST0, bake.SIZE0 = 60000, 2048
    import touch; touch.R0 = bake.SIZE0
    bake.main(L["name"])


def touched(name, pose=None):
    """only the touches of the face (touch.py), on pictures already baked"""
    import touch; close_line(name); touch.R0 = 2048; print(touch.one((name + "_c", True, "")), flush=True)


def look(name, pose):
    """the bones' pose on the bare body, from three sides"""
    import quick
    L = close_line(name); w = ride.person(L); st = Stand(w.P, POSES[pose]); V = go(st.matrices(), w.P.W, w.P.v); f = w.P.f; f = np.vstack([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]); out = WORK + "look/"; ps = []
    for i, e in enumerate(((.6, 1.2, 3.6), (3.4, 1.2, .8), (-2.4, 1.4, -2.8))): quick.shot(out + f"c{i}_{name}.png", [(V, f, (.55, .45, .40))], e, (0, .95, 0), 30, (420, 800)); ps.append(out + f"c{i}_{name}.png")
    quick.row(ps, out + f"close_{name}_{pose}.png"); print(out + f"close_{name}_{pose}.png")


if __name__ == "__main__":
    what = dict(stand=stand, pose=posed, bake=baked, touch=touched, look=look)
    name = sys.argv[2]; pose = sys.argv[3] if len(sys.argv) > 3 else CAST[name][0] if name in CAST else "rest"
    for a in sys.argv[1].split("+"): what[a](name, pose)

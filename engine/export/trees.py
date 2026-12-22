"""Part `trees`, first half: the street trees near the block (rings A and B) grown anew (trees_grow.py), ready for engine/export/trees.mjs.

  python -I engine/export/trees.py [--out stage dir] [--looks 4]

Takes over from part props (agreed with PROPS) the rows of round7's props tiles of these kinds within 120 m of the block: tree_ficus,
tree_pittosporum, tree_olive, tree_young, tree_cherry, tree_elm, tree_brisbane, tree_magnolia, tree_plane, tree_ginkgo, tree_plum, tree_metrosideros.
Per species 4 looks (young: 4 species), their heights at the quarters of the heights wanted near the block; a tree takes the look nearest in
height that its neighbours within 15 m do not have, scaled 0.8 to 1.25. The pictures: leaf sheets (trees_tex.py) and the bark sets (Poly Haven,
CC0). Writes stage.json + stage.bin (meshes, materials) and rows.json (where each tree stands, which look, its scale); trees.mjs sets them onto
GROUND's beds and turns each so that its pruned side (+x of the look) faces the kerb.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trees_grow as TG  # noqa: E402
import trees_tex as TT  # noqa: E402

SF = Path.home() / "scratch-ref/sf-drive"
R7 = SF / "round7"
BLOCK, REACH = (700, 2010, 960, 2260), (25, 120)
KINDS = {f"tree_{k}": k for k in ("ficus", "pittosporum", "olive", "young", "cherry", "elm", "brisbane", "magnolia", "plane", "ginkgo", "plum", "metrosideros")}
REF = {"ginkgo": 9.0, "plum": 6.0}
MAXH = {"plum": 7.5}                                      # a purple-leaf plum stays small, whatever the row asks
BUDGET = 350_000                                           # triangles of one tree                         # round7's manifest has no height for these; its others are the species' ref


def ring(x, z):
    d = math.hypot(max(BLOCK[0] - x, 0, x - BLOCK[2]), max(BLOCK[1] - z, 0, z - BLOCK[3]))
    return 0 if d <= REACH[0] else 1 if d <= REACH[1] else 2


def rows():
    man = json.loads((R7 / "assets/props/manifest.json").read_text())["kinds"]
    out = []
    for f in sorted((R7 / "data/props").glob("*_*.json")):
        i, j = map(int, f.stem.split("_"))
        if (i + 1) * 256 < BLOCK[0] - 130 or i * 256 > BLOCK[2] + 130 or (j + 1) * 256 < BLOCK[1] - 130 or j * 256 > BLOCK[3] + 130:
            continue
        for kind, L in json.loads(f.read_text()).items():
            if kind not in KINDS:
                continue
            ref = man.get(f"{kind}.v0", {}).get("ref") or REF.get(KINDS[kind], 7.0)
            for n in L:
                x, z = n[0] + i * 256, n[2] + j * 256
                if ring(x, z) <= 1:
                    out.append(dict(kind=kind, species=KINDS[kind], x=x, y=n[1], z=z, heading=n[3], want=n[4] * ref, ring=ring(x, z)))
    return out


class Stage:
    def __init__(self, out: Path):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.f = open(out / "stage.bin", "wb")
        self.at = 0
        self.meshes, self.materials, self.mat_of = [], [], {}

    def put(self, a):
        b = np.ascontiguousarray(a).tobytes()
        here = self.at
        self.f.write(b)
        pad = (-len(b)) % 16
        self.f.write(b"\0" * pad)
        self.at += len(b) + pad
        return here

    def material(self, name, sp):
        if name in self.mat_of:
            return self.mat_of[name]
        tex = self.tex
        if name.endswith(" leaves"):
            top, under = TG.leaf_top(sp), TG.lin(sp.leaf_under)
            m = dict(name=f"trees/{name}", family="tree", flags=["cutout", "thin"], color=str(tex / f"leaf_{sp.name}_c.png"),
                     detail=str(tex / f"leaf_{sp.name}_d.png"), rough=1, metal=0, bump=.6,
                     p=[sp.through, sp.gloss, min(1, sp.gloss + .3), sp.coat, *under.round(4).tolist(), sp.under_mix,
                        round(float(top @ np.array([.2126, .7152, .0722])), 5), 0, 0, 0])
        elif name.endswith(" bark"):
            b = sp.bark
            raw = TT.RAW / b
            m = dict(name=f"trees/{name}", color=str(raw / f"{b}_diff_2k.jpg"),
                     detail=dict(normal=str(raw / f"{b}_nor_gl_2k.jpg"), gl=True, rough=[str(raw / f"{b}_rough_2k.jpg"), 0]),
                     height=str(tex / f"{b}_h.png"), base=self.bark[f"base {sp.name}"], rough=1, metal=0, bump=1)
        elif name.endswith(" twig"):
            m = dict(name=f"trees/{name}", flags=["cutout"], rough=.75, metal=0)       # cutout (no picture: all solid) lets the far levels thin twigs as leaves
        elif name.endswith(" cut"):
            m = dict(name=f"trees/{name}", rough=.85, metal=0)
        elif name.endswith(" fruit"):
            m = dict(name=f"trees/{name}", rough=.45, metal=0, p=[0, .2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        elif name == "stake":
            m = dict(name="trees/stake", rough=.8, metal=0)
        else:  # tie
            m = dict(name="trees/tie", rough=.6, metal=0)
        m.setdefault("family", "pbr")
        m.setdefault("flags", [])
        m.setdefault("p", [0] * 12)
        self.materials.append(m)
        self.mat_of[name] = len(self.materials) - 1
        return self.mat_of[name]

    def mesh(self, name, pieces, sp):
        P, N, UV, C, I, M = [], [], [], [], [], []
        n = 0
        for mat, d in pieces.items():
            k = self.material(mat, sp)
            P.append(d["pos"]), N.append(d["nrm"]), UV.append(d["uv"]), C.append(d["col"])
            I.append(d["idx"].astype(np.int64).reshape(-1, 3) + n)
            M.append(np.full(len(d["idx"]) // 3 if d["idx"].ndim == 1 else len(d["idx"]), k, np.uint16))
            n += len(d["pos"])
        pos = np.concatenate(P).astype(np.float32)
        idx = np.concatenate(I).astype(np.uint32)
        mats = np.concatenate(M)
        assert len(mats) == len(idx)
        e = dict(name=name, verts=len(pos), tris=len(idx), pos=self.put(pos), nrm=self.put(np.concatenate(N).astype(np.float32)),
                 uv=self.put(np.concatenate(UV).astype(np.float32)), col=self.put(np.concatenate(C).astype(np.uint8)),
                 x=self.put(np.zeros(len(pos), np.uint32)), idx=self.put(idx), mats=self.put(mats),
                 lo=pos.min(0).round(3).tolist(), hi=pos.max(0).round(3).tolist())
        self.meshes.append(e)
        return len(self.meshes) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(SF / "work/items/trees/stage"))
    ap.add_argument("--looks", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    st = Stage(out)
    st.tex = out / "tex"
    st.bark = TT.bark_means(st.tex)
    R = rows()
    print(f"{len(R)} trees in rings A and B", {k: sum(1 for r in R if r['kind'] == k) for k in KINDS})
    looks = {}                                             # kind -> [(mesh, height)]
    info = dict(kinds={})
    for kind, spn in KINDS.items():
        want = np.array([r["want"] for r in R if r["kind"] == kind])
        if not len(want):
            continue
        if spn == "young":
            plan = [(s, float(np.clip(np.median(want) * f, 3.2, 4.8)), True) for s, f in zip(TG.YOUNG, (1.0, .92, 1.08, .97))]
        else:
            q = np.quantile(want, [.12, .4, .65, .9][:a.looks]) if len(want) > 3 else np.full(min(a.looks, 2), np.median(want))
            plan = [(spn, float(np.clip(h, 3.4, MAXH.get(spn, 15))), False) for h in q]
        looks[kind] = []
        for v, (s, h, young) in enumerate(plan):
            tl = time.time()
            if not (st.tex / f"leaf_{s}_c.png").exists():
                TT.leaf_sheet(s, st.tex)
            if not (st.tex / f"{TG.SPECIES[s].bark}_h.png").exists():
                TT.bark_height(TG.SPECIES[s].bark, st.tex)
            k = 1.0
            for _ in range(3):                             # at most BUDGET triangles a tree: fewer leaves if need be
                tree, pieces = TG.grow(s, h, seed=1000 + 37 * v + len(kind), young=young, leaf_k=k)
                n = sum(len(d["idx"]) for d in pieces.values())
                lv = sum(len(d["idx"]) for mt, d in pieces.items() if mt.endswith("leaves"))
                if n <= BUDGET or not lv:
                    break
                k *= max(.3, (BUDGET * .97 - (n - lv)) / lv)
            m = st.mesh(f"{kind} {v} ({s} {h:.1f} m)", pieces, TG.SPECIES[s])
            looks[kind].append((m, h))
            info["kinds"][f"{kind}.{v}"] = dict(species=s, height=round(h, 2), tris=st.meshes[m]["tris"], seconds=round(time.time() - tl, 1))
            print(f"  {kind}.{v} {s} {h:.1f} m: {st.meshes[m]['tris']} triangles, {time.time() - tl:.1f} s", flush=True)
    # each tree: the nearest look in height that its neighbours of the same kind within 15 m do not have
    placed = []
    rng = np.random.default_rng(7)
    for r in sorted(R, key=lambda r: (r["ring"], r["x"], r["z"])):
        L = looks[r["kind"]]
        near = {p["look"] for p in placed if p["kind"] == r["kind"] and math.hypot(p["x"] - r["x"], p["z"] - r["z"]) < 15}
        cost = []
        for v, (m, h) in enumerate(L):
            off = abs(math.log(r["want"] / h))
            cost.append((off > .223) * (off - .223) * 20 + off * 2 + (v in near) * 1.0 + rng.random() * .3)
        v = int(np.argmin(cost))
        m, h = L[v]
        placed.append(dict(kind=r["kind"], look=v, mesh=m, x=round(r["x"], 3), y=round(r["y"], 3), z=round(r["z"], 3), heading=r["heading"],
                           scale=round(float(np.clip(r["want"] / h, .8, 1.25)), 3), ring=r["ring"]))
    st.f.close()
    info["trees"] = len(placed)
    info["unique triangles"] = int(sum(m["tris"] for m in st.meshes))
    info["drawn triangles"] = int(sum(st.meshes[p["mesh"]]["tris"] for p in placed))
    (out / "rows.json").write_text(json.dumps(placed))
    (out / "stage.json").write_text(json.dumps(dict(part="trees", bin="stage.bin", meshes=st.meshes, materials=st.materials, info=info), indent=0))
    print(json.dumps({k: v for k, v in info.items() if k != "kinds"}), f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

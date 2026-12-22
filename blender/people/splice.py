"""A set that is out already, with a few looks made anew:  py splice.py <set that is out> <folder of export.py with only those looks> <new set>
Everything else stays as it was, file for file, so that only the new looks, crowd.bin and people.json have to go out. The heights of every look come from looks.py.
The new set is written like stage.py writes: files first, each under a name of its own, people.json last; nothing in the old set is touched."""
import hashlib, json, os, shutil, sys
import numpy as np
from looks import LOOKS


def crowd(folder, d):
    b = open(f"{folder}/{d['files']['crowd']}", "rb").read(); nc, nt = np.frombuffer(b, "<u4", 2); C = np.frombuffer(b, np.uint8, nc * 16, 8).reshape(nc, 16); T = np.frombuffer(b, "<u2", nt * 3, 8 + nc * 16).reshape(nt, 3); return C, T


def copy(a, b):
    if not os.path.exists(b): os.makedirs(os.path.dirname(b), exist_ok=True); shutil.copyfile(a, b + ".part"); os.replace(b + ".part", b)


def main(old, new, out):
    A, B = (json.load(open(f + "/people.json")) for f in (old, new)); assert A["files"]["moves"] == B["files"]["moves"] and A["clips"] == B["clips"], "the clips differ: make the whole set"
    CA, TA = crowd(old, A); CB, TB = crowd(new, B); by = {l["name"]: l for l in B["looks"]}; tall = {l["name"]: list(l["tall"]) for l in LOOKS}; C, T, looks, nc, nt = [], [], [], 0, 0
    for l in A["looks"]:
        s, c_, t_ = (by[l["name"]], CB, TB) if l["name"] in by else (l, CA, TA); l = json.loads(json.dumps(s)); l["tall"] = tall[l["name"]]
        for f in l["forms"][1:]: C.append(c_[f["corner"]:f["corner"] + f["corners"]]); T.append(t_[f["tri"]:f["tri"] + f["tris"]]); f["corner"], f["tri"] = nc, nt; nc += f["corners"]; nt += f["tris"]
        looks.append(l)
    assert set(by) <= {l["name"] for l in looks}, "a look that the old set does not have"
    data = np.array([nc, nt], "<u4").tobytes() + np.concatenate(C).tobytes() + np.concatenate(T).tobytes(); name = f"crowd.{hashlib.sha256(data).hexdigest()[:10]}.bin"
    files = dict(A["files"], crowd=name, cloth=A["files"].get("cloth", {}) | B["files"].get("cloth", {})); d = dict(A, files=files, looks=looks)
    for l in looks:
        src = new if l["name"] in by else old
        for p in [*l["pictures"].values(), *([l["forms"][0]["file"], *l["forms"][0]["pictures"].values()] if l["forms"][0] else [])]: copy(f"{src}/{p}", f"{out}/{p}")
    for k, q in files["cloth"].items():
        for p in q.values(): copy(f"{new if k in B['files'].get('cloth', {}) else old}/{p}", f"{out}/{p}")
    copy(f"{old}/{A['files']['moves']}", f"{out}/{A['files']['moves']}"); copy(f"{old}/moves.json", f"{out}/moves.json")
    open(f"{out}/{name}.part", "wb").write(data); os.replace(f"{out}/{name}.part", f"{out}/{name}")
    json.dump(d, open(f"{out}/people.json.part", "w")); os.replace(f"{out}/people.json.part", f"{out}/people.json")
    print(len(looks), "looks,", len(by), "new:", " ".join(sorted(by)), "|", nc, "corners", nt, "triangles in", name)


if __name__ == "__main__": main(*(a.rstrip("/") for a in sys.argv[1:4]))

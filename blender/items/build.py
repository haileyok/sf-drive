"""Build items: runs the recipes in several Blenders at once (CPU only) and packs the results.

  venv/bin/python blender/items/build.py [--jobs 10] [--pack home] [kind ...]     nothing named = everything
Every recipes_<pack>.py is one pack. Each kind is kept in WORK/items/built/<kind>.npz, so naming a few kinds rebuilds only those
(and those whose labels have moved). ITEMS_COARSE=1 keeps the fine forms that are there and makes only the coarse and the far ones again (when only the thinning in itemkit.py has changed).
Writes lib/<pack>.sfm, the small files the game reads (itemlib.py) and catalogue.json into the staging folder (ITEMS_OUT); publish.sh checks them and copies them to public/assets/items.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "pipeline")]
SCRATCH = Path.home() / "scratch-ref/sf-drive"
BUILT = Path(os.environ.get("ITEMS_BUILT") or SCRATCH / "work/items/built")        # (a test builds elsewhere)
OUT = Path(os.environ.get("ITEMS_OUT") or Path.home() / "scratch-ref/sf-drive/work/items/stage")
BLENDER = SCRATCH / "tools/blender-5.3.1-linux-x64/blender"
RUN = str(time.time())
PACKS = [f.stem[8:] for f in sorted(HERE.glob("recipes_*.py"))]


def worker(argv):
    """inside Blender: build the kinds named after --, one npz each"""
    import importlib
    import traceback
    import bpy
    import numpy as np
    import itemkit
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for p in PACKS:
        importlib.import_module("recipes_" + p)
    for d in itemkit.KINDS.values():        # one recipes file may import another
        d["pack"] = d["fn"].__module__.removeprefix("recipes_")
    if argv[0] == "list":
        print("KINDS " + json.dumps({k: d["pack"] for k, d in itemkit.KINDS.items()}))
        return
    for name in argv:
        d, t0, arrays, info = itemkit.KINDS[name], time.time(), {}, []
        itemkit.USED.clear(), itemkit.LOST.clear()
        try:
            old = {}
            if os.environ.get("ITEMS_COARSE") and (BUILT / f"{name}.npz").exists():
                z = np.load(BUILT / f"{name}.npz")
                for a in z.files:
                    if a != "meta" and a.split(".")[1] == "0":
                        n, _, m, k = a.split(".")
                        old.setdefault(int(n), {}).setdefault(m, {})[k] = z[a]
                old = {n: list(v.items()) for n, v in old.items()} if len(old) == d["looks"] else {}
                itemkit.USED.update(json.loads(str(z["meta"]))["labels"] if old else {})
            for n in range(d["looks"]):
                cache = {}
                for lod in (0, 1, 2):
                    itemkit.COVER.clear()
                    meshes = itemkit.build(name, n, lod, cache, old.get(n))
                    if itemkit.COVER and itemkit.COVER[0] < (.7, .55)[lod - 1]:
                        print(f"THIN {name}.v{n}.l{lod} keeps {itemkit.COVER[0]:.0%} of its leaves", flush=True)
                    for m, a in meshes:
                        for k, v in a.items():
                            arrays[f"{n}.{lod}.{m}.{k}"] = v
                    info.append({"look": n, "lod": lod, "tris": sum(len(a["index"]) for _, a in meshes), "cut": sum(len(a["index"]) for m, a in meshes if m == "item_cut")})
        except Exception:
            traceback.print_exc()
            print(f"FAILED {name}", flush=True)
            continue
        meta = {k: v for k, v in d.items() if k != "fn"} | {"info": info, "seconds": round(time.time() - t0, 1), "labels": dict(itemkit.USED), "run": os.environ.get("ITEMS_RUN")}
        np.savez(BUILT / f"{name}.npz", meta=json.dumps(meta), **arrays)
        lost = [max((l for f, l, _ in itemkit.LOST if f == form), default=0) for form in (1, 2)]
        print(f"BUILT {name} {meta['seconds']} s, tris {[i['tris'] for i in info]} coarse lose {lost[0]:.0%} {lost[1]:.0%}, times {max((q for *_, q in itemkit.LOST), default=1)}", flush=True)


def blender(argv):
    cmd = ["taskset", "-c", "0-11,24-35", "nice", "-n", "19", str(BLENDER), "-b", "--factory-startup", "-noaudio", "-t", "2", "-P", str(__file__), "--", *argv]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "ITEMS_RUN": RUN}
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)


def stale(name, lab):
    """a kind whose labels have moved on their sheets since it was built"""
    import numpy as np
    f = BUILT / f"{name}.npz"
    if not f.exists():
        return False
    m = json.loads(str(np.load(f)["meta"])).get("labels")
    return m is None or any(n not in lab or [lab[n]["sheet"], *lab[n]["uv"]] != v for n, v in m.items())


def pack(names, only=None):
    """all built kinds -> one .sfm per pack, the small files of the game and the catalogue; only: just the packs with these kinds, the rest of the catalogue stays (for trying things out)"""
    import numpy as np
    import itemlib
    import sfm
    cat, packs = {}, {}
    if only:
        mine = {names[k] for k in only}
        cat = json.loads((OUT / "catalogue.json").read_text())
        names = {k: p for k, p in names.items() if p in mine}
    for name, pk in sorted(names.items()):
        f = BUILT / f"{name}.npz"
        if not f.exists():
            print("not built:", name)
            continue
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        lo, hi, lods, half = np.full(3, 9e9), np.full(3, -9e9), [[], [], []], [0.0] * meta["looks"]
        for i in meta["info"]:
            lods[i["lod"]].append(i["tris"])
            for m in ("item", "item_cut", "glow"):
                key = f"{i['look']}.{i['lod']}.{m}."
                if key + "position" not in z:
                    continue
                a = {k[len(key):]: z[k] for k in z.files if k.startswith(key)}
                if i["lod"] == 0:
                    lo, hi = np.minimum(lo, a["position"].min(0)), np.maximum(hi, a["position"].max(0))
                    half[i["look"]] = max(half[i["look"]], round(float(np.abs(a["position"][:, 0]).max()), 3))
                a["normal"] = a["normal"] / 127
                packs.setdefault(pk, []).append({"name": f"{name}.v{i['look']}.l{i['lod']}", "material": m, **a})
        r = lambda v: [round(float(x), 3) for x in v]
        cat[name] = {"pack": pk, "looks": meta["looks"], "size": r(hi - lo), "min": r(lo), "max": r(hi), "lods": [round(sum(l) / len(l)) for l in lods],
                     "places": meta["places"], "group": meta["group"], "stack": meta["stack"], "lit": meta["lit"] or any(k.split(".")[2] == "glow" for k in z.files if k != "meta"), "back": meta["back"], "scale": meta["scale"], "half": half} | ({"mount": meta["mount"]} if meta.get("mount") else {})
        if meta.get("base", meta["looks"]) < meta["looks"]:     # look n and look n + base are the same thing made once more
            cat[name]["base"] = meta["base"]
        if meta.get("fits"):
            cat[name]["fits"] = {i: {"for": [v for v in f if v is not True]} | ({"own": 1} if True in f else {}) for i, f in meta["fits"].items()}
        if meta["group"] == "scrub" or name == "fennel" or {"wall_climb", "garage_top"} & set(meta["places"]):  # half width, half depth and height of each look without the longest twigs: items_wild.py and fixtures.ts plant by them
            cat[name]["each"] = [r([np.percentile(np.abs(q[:, 0]), 97), np.percentile(np.abs(q[:, 2]), 97), np.percentile(q[:, 1], 98)]) for i in range(meta["looks"]) for q in [np.concatenate([z[k] for k in z.files if k.startswith(f"{i}.0.") and k.endswith(".position")])]]
        if meta.get("plain"):       # what is painted on a wall has looks of very different sizes: [left, bottom, right, top] of each
            cat[name]["box"] = [r([*np.min(q, 0)[:2], *np.max(q, 0)[:2]]) for i in range(meta["looks"]) for q in [z[f"{i}.0.item.position"]]]
        if name.startswith("hanging_"):       # the same of what hangs over the edge of a wall: items_walls.py
            cat[name]["box"] = [r([*np.min(q, 0)[:2], *np.max(q, 0)[:2]]) for i in range(meta["looks"]) for q in [np.concatenate([z[k] for k in z.files if k.startswith(f"{i}.0.") and k.endswith(".position")])]]
    for pk, meshes in packs.items():
        sfm.write(OUT / f"lib/{pk}.sfm", meshes)
        print(f"lib/{pk}.sfm", len(meshes), "meshes", round((OUT / f"lib/{pk}.sfm").stat().st_size / 1e6, 1), "MB")
    size, n = itemlib.split(OUT / "lib", [m for ms in packs.values() for m in ms], part=bool(only))
    print(f"lib/<kind>...: {n} small files, {size / 1e6:.1f} MB")
    tmp = OUT / ".catalogue.tmp"
    tmp.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(cat.items())) + "\n}\n")
    os.replace(tmp, OUT / "catalogue.json")


def main():
    a = sys.argv[1:]
    jobs = int(a.pop(a.index("--jobs") + 1)) if "--jobs" in a else 10
    only = a.pop(a.index("--pack") + 1) if "--pack" in a else None
    quick = "--quick" in a
    a = [x for x in a if not x.startswith("--")]
    BUILT.mkdir(parents=True, exist_ok=True)
    p = blender(["list"])
    txt = p.communicate()[0]
    line = next((l for l in txt.splitlines() if l.startswith("KINDS ")), None)
    if not line:
        sys.exit(txt[-3000:])
    kinds = json.loads(line[6:])
    lab = json.loads((OUT / "labels.json").read_text())["labels"]
    todo = [k for k in kinds if ((not a or k in a) and (not only or kinds[k] == only)) or stale(k, lab)]
    miss = set(a) - set(kinds)
    if miss:
        sys.exit(f"no such kind: {miss}")
    t0 = time.time()
    n = min(jobs, len(todo))
    # slow kinds first, dealt out in turn
    took = {k: json.loads(str(__import__("numpy").load(BUILT / f"{k}.npz")["meta"]))["seconds"] if (BUILT / f"{k}.npz").exists() else 10 for k in todo}
    todo.sort(key=lambda k: -took[k])
    ps = [blender(todo[i::n]) for i in range(n)]
    bad = 0
    for p in ps:
        for l in p.communicate()[0].splitlines():
            if l.startswith(("BUILT ", "THIN ")):
                print(l)
            elif any(w in l for w in ("Error", "Traceback", "FAILED", "  File", "assert")):
                print(l)
                bad += l.startswith("FAILED")
    lost = [k for k in todo if json.loads(str(__import__("numpy").load(BUILT / f"{k}.npz")["meta"])).get("run") != RUN] if not bad else []
    if lost:
        sys.exit(f"Blender died on the way, not built: {lost}")
    pack(kinds, todo if quick else None)
    print(f"{len(todo)} kinds in {time.time() - t0:.0f} s, {bad} failed")


if __name__ == "__main__":
    if "--" in sys.argv and "bpy" in sys.modules:
        worker(sys.argv[sys.argv.index("--") + 1:])
    else:
        main()
